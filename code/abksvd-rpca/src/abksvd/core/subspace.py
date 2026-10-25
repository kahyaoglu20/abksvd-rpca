"""Online robust subspace tracking: the per-frame workhorse.

Batch PCP needs a window of frames and many SVDs; an edge device needs a
fixed, small cost per frame. This module keeps the background as a rank-r
subspace ``U`` (``d × r``, orthonormal) with singular values ``σ`` of an
exponentially weighted window of past *clean* frames, and per frame does:

1. **Robust projection.** Alternate a least-squares fit of the coefficients
   ``v`` and a proximal step on the residual,

       v ← argmin ‖P_Ω(x − s − U v)‖,      s ← prox(x − U v; κ·σ̂),

   where ``σ̂`` is the MAD scale of the residual and ``Ω`` excludes pixels
   the caller protects (e.g. confirmed tracks). Two alternations suffice:
   the first fit is pulled by the foreground, the prox removes it, the
   second fit is clean.

2. **Incremental SVD update** (Brand, 2002) with the cleaned column
   ``c = x − s``, protected pixels imputed from the background fit, and
   forgetting factor ``f``: the new state is the SVD of ``[√f·UΣ, c]``,
   obtained from a ``(r+1)×(r+1)`` core matrix. Protected pixels never leak
   into the model, which is what stops slow or stopped targets from being
   absorbed into the background ("ghosting").

3. **Rank selection** against the Marchenko–Pastur edge of the noise:
   components count only if ``σ_i > margin · σ̂·(√d + √n_eff)`` with
   ``n_eff = 1/(1 − f)``. No thresholds in signal units.

Cost per frame: ``O(d·r²)`` flops and ``O(d·r)`` memory, all BLAS-shaped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .noise import noise_singular_edge, robust_sigma
from .prox import Prox, get_prox


@dataclass(slots=True)
class Projection:
    background: np.ndarray   # U v, the model's explanation of x
    residual: np.ndarray     # x − background
    sparse: np.ndarray       # prox(residual): the outlier estimate used for cleaning
    sigma: float             # robust residual scale
    coeffs: np.ndarray


class RobustSubspace:
    def __init__(
        self,
        dim: int,
        *,
        rank_max: int = 6,
        rank_min: int = 1,
        forgetting: float = 0.97,
        kappa: float = 2.5,
        inner_iters: int = 2,
        prox: str | Prox = "soft",
        rank_margin: float = 1.5,
        sigma_stride: int = 4,
        sigma_floor: float = 0.0,
        reorth_every: int = 64,
        dtype: type = np.float32,
    ) -> None:
        if not 0.0 < forgetting < 1.0:
            raise ValueError("forgetting must lie in (0, 1)")
        if not 1 <= rank_min <= rank_max:
            raise ValueError("need 1 <= rank_min <= rank_max")
        self.dim = int(dim)
        self.rank_max = int(rank_max)
        self.rank_min = int(rank_min)
        self.forgetting = float(forgetting)
        self.kappa = float(kappa)
        self.inner_iters = max(1, int(inner_iters))
        self.prox = get_prox(prox) if isinstance(prox, str) else prox
        self.rank_margin = float(rank_margin)
        self.sigma_stride = int(sigma_stride)
        # Physical lower bound on the residual scale (quantisation, photon or point counting).
        # Without it, sparse or saturated data — mostly exact zeros — give a MAD of zero.
        self.sigma_floor = float(sigma_floor)
        self.reorth_every = int(reorth_every)
        self.dtype = np.dtype(dtype)
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        self.U = np.zeros((self.dim, 0), self.dtype)
        self.s = np.zeros(0)
        self.noise = float("nan")
        self.updates = 0
        self._noise_samples = 0

    def seed(self, U: np.ndarray, s: np.ndarray, noise: float | None = None) -> None:
        """Initialise from a batch decomposition (e.g. a PCP bootstrap)."""
        if U.shape[0] != self.dim:
            raise ValueError(f"basis has {U.shape[0]} rows, expected {self.dim}")
        k = min(self.rank_max, U.shape[1])
        self.U = np.ascontiguousarray(U[:, :k], dtype=self.dtype)
        self.s = np.asarray(s[:k], dtype=np.float64)
        if noise is not None and np.isfinite(noise) and noise > 0:
            self.noise = float(noise)
            self._noise_samples = max(self._noise_samples, 8)
        self._orthonormalise()

    def remap(self, mapped_U: np.ndarray) -> None:
        """Re-express the model on a new grid.

        ``mapped_U`` holds the current basis vectors resampled to the new
        grid (not orthonormal any more). The represented matrix ``UΣ`` is
        carried over exactly up to the resampling itself.
        """
        self.dim = int(mapped_U.shape[0])
        self.U = np.ascontiguousarray(mapped_U, dtype=self.dtype)
        self._orthonormalise()

    @property
    def ready(self) -> bool:
        return self.U.shape[1] > 0

    @property
    def n_eff(self) -> float:
        return 1.0 / (1.0 - self.forgetting)

    @property
    def rank(self) -> int:
        """Effective rank: components clearly above the noise edge."""
        k = self.U.shape[1]
        if k == 0:
            return 0
        if not np.isfinite(self.noise) or self.noise <= 0.0:
            return min(k, self.rank_min)
        edge = self.rank_margin * noise_singular_edge(self.noise, self.dim, self.n_eff)
        r = int(np.count_nonzero(self.s > edge))
        return max(min(self.rank_min, k), min(r, k))

    @property
    def separability(self) -> float:
        """``σ_{r+1}/σ_r``: near 0 when background and the rest separate cleanly."""
        r = self.rank
        if r == 0 or self.s[r - 1] <= 0.0:
            return float("nan")
        if r < self.s.size:
            nxt = self.s[r]
        elif np.isfinite(self.noise):
            nxt = noise_singular_edge(self.noise, self.dim, self.n_eff)
        else:
            return float("nan")
        return float(min(1.0, nxt / self.s[r - 1]))

    def orthogonality_error(self) -> float:
        k = self.U.shape[1]
        if k == 0:
            return 0.0
        G = self.U.T.astype(np.float64) @ self.U.astype(np.float64)
        return float(np.max(np.abs(G - np.eye(k))))

    # ------------------------------------------------------------- per frame

    def project(self, x: np.ndarray, protect: np.ndarray | None = None) -> Projection:
        """Fit the background to ``x`` robustly; ``protect`` marks pixels to ignore."""
        x = np.asarray(x, dtype=self.dtype)
        r = self.rank
        if r == 0:
            sigma = max(robust_sigma(x, self.sigma_stride), self.sigma_floor)
            zero = np.zeros_like(x)
            return Projection(zero, x.copy(), self.prox(x, self.kappa * sigma), sigma, np.zeros(0))

        Ur = self.U[:, :r]
        if protect is not None and protect.any():
            idx = np.flatnonzero(protect)
            Uc = Ur[idx]
            # Gram of the visible rows: UᵀU − U_cᵀU_c = I − U_cᵀU_c (U is orthonormal).
            G = np.eye(r) - Uc.T.astype(np.float64) @ Uc
            G[np.diag_indices(r)] += 1e-6
        else:
            idx, Uc, G = None, None, None

        s = None
        for _ in range(self.inner_iters):
            y = x if s is None else x - s
            v = Ur.T @ y
            if idx is not None:
                v = np.linalg.solve(G, v - Uc.T @ y[idx]).astype(self.dtype)
            b = Ur @ v
            e = x - b
            sigma = max(robust_sigma(e, self.sigma_stride), self.sigma_floor)
            s = self.prox(e, self.kappa * sigma)
        return Projection(b, e, s, sigma, v)

    def update(self, x: np.ndarray, proj: Projection, protect: np.ndarray | None = None,
               raw: np.ndarray | None = None) -> None:
        """Fold the cleaned frame into the subspace (incremental SVD with forgetting).

        ``protect`` pixels are imputed from the background fit (never learned);
        ``raw`` pixels are learned as observed, outliers included — the way to
        let the model absorb a change it should accept (a newly parked car).
        """
        x = np.asarray(x, dtype=self.dtype)
        c = x - proj.sparse
        if raw is not None and raw.any():
            c[raw] = x[raw]
        if protect is not None and protect.any():
            c[protect] = proj.background[protect]
        if proj.coeffs.size:   # without a basis the residual scale is the image's, not the noise's
            self._track_noise(proj.sigma)
        self._isvd(c)
        self.updates += 1
        if self.reorth_every and self.updates % self.reorth_every == 0:
            self._orthonormalise()

    def step(self, x: np.ndarray, protect: np.ndarray | None = None, learn: bool = True) -> Projection:
        proj = self.project(x, protect)
        if learn:
            self.update(x, proj, protect)
        return proj

    # -------------------------------------------------------------- internals

    def _track_noise(self, sigma: float) -> None:
        if not np.isfinite(sigma) or sigma <= 0.0:
            return
        # Running mean while young, then an EMA with the model's own memory.
        self._noise_samples += 1
        a = max(1.0 / self._noise_samples, 1.0 - self.forgetting)
        self.noise = float(sigma) if not np.isfinite(self.noise) else (1.0 - a) * self.noise + a * float(sigma)

    def _isvd(self, c: np.ndarray) -> None:
        k = self.U.shape[1]
        cn = float(np.linalg.norm(c))
        if k == 0:
            if cn > 0.0:
                self.U = (c / cn).reshape(-1, 1).astype(self.dtype)
                self.s = np.array([cn])
            return
        f = np.sqrt(self.forgetting)
        p = self.U.T @ c
        q = c - self.U @ p
        rho = float(np.linalg.norm(q))
        grow = rho > 1e-7 * max(cn, self.s[0])
        core = np.zeros((k + 1, k + 1) if grow else (k, k + 1))
        core[:k, :k] = np.diag(f * self.s)
        core[:k, k] = p
        if grow:
            core[k, k] = rho
        Uk, sk, _ = np.linalg.svd(core, full_matrices=False)
        keep = min(self.rank_max, sk.size)
        Uk = Uk[:, :keep].astype(self.dtype)
        U_new = self.U @ Uk[:k]
        if grow:
            U_new += np.outer(q / rho, Uk[k])
        self.U = U_new
        self.s = sk[:keep]

    def _orthonormalise(self) -> None:
        if self.U.shape[1] == 0:
            return
        Q, R = np.linalg.qr(self.U.astype(np.float64))
        Ur, sr, _ = np.linalg.svd(R * self.s[: R.shape[1]], full_matrices=False)
        self.U = (Q @ Ur).astype(self.dtype)
        self.s = sr
