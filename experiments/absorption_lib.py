"""Shared pieces of the absorption experiments (P02, E1): scenes, estimators, predictors.

Two estimators are compared on the same frames:

* ``implemented`` — :class:`abksvd.core.RobustSubspace` exactly as the pipeline
  uses it (float32, Brand iSVD truncated to ``rank_max``, MP rank rule).
* ``ideal`` — :class:`ExactWindowPCA`: the exact SVD of the exponentially
  weighted window of cleaned columns (float64, no truncation inside the
  window), with the same robust projection, cleaning and rank rule. It is the
  estimator the theory talks about.

and two predictors that see only the *clean* background (no target):

* scalar leverage law — the fit on a target pixel moves by h_t·(innovation),
  h_t = Σ_k v_k²/s_k² (Lemma A with frozen coefficients);
* vector RLS law — each target pixel's loading follows exponentially
  weighted recursive least squares on the background's temporal
  coefficients z_t expressed in a fixed basis (Lemma A in full; includes the
  "excursion" term when the coefficients drift).
"""
from __future__ import annotations

import math
import pathlib
import sys
from dataclasses import dataclass

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))

from abksvd.core import RobustSubspace  # noqa: E402
from abksvd.core.noise import gaussian_threshold, noise_singular_edge, robust_sigma  # noqa: E402
from abksvd.core.prox import get_prox  # noqa: E402
from abksvd.detect.components import dilate  # noqa: E402

K_DET = gaussian_threshold(1e-4)   # 3.89: detection threshold at the pipeline's default P_fa
HOLD = 5                           # frames the target residual must stay below K_DET to count as absorbed


# --------------------------------------------------------------------------- scenes

@dataclass
class SceneSpec:
    h: int = 120
    w: int = 160
    sigma: float = 0.012          # the synthetic camera's noise level
    mean_image: bool = True       # real video always has one; False is the zero-mean control
    drift_amp: tuple[float, ...] = (0.03, 0.02)    # amplitudes of the slowly varying patterns
    drift_period: tuple[float, ...] = (420.0, 690.0)


class Scene:
    """Background = mean image + slowly varying smooth patterns; i.i.d. Gaussian noise."""

    def __init__(self, spec: SceneSpec, rng: np.random.Generator) -> None:
        H, W = spec.h, spec.w
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        mean = 0.45 + 0.08 * np.cos(2 * np.pi * xx / W) * np.cos(np.pi * yy / H) + 0.05 * np.sin(np.pi * xx / W)
        pats = [np.cos(np.pi * yy / H), np.cos(2 * np.pi * xx / W + 0.3) * np.sin(np.pi * yy / H),
                np.sin(2 * np.pi * yy / H) * np.cos(np.pi * xx / W)]
        k = len(spec.drift_amp)
        self.spec = spec
        self.mean = (1.0 if spec.mean_image else 0.0) * mean.reshape(-1)
        self.P = np.column_stack([p.reshape(-1) / np.linalg.norm(p) for p in pats[:k]]) * math.sqrt(H * W)
        self.amp = np.asarray(spec.drift_amp, float)
        self.period = np.asarray(spec.drift_period[:k], float)
        self.phase = rng.uniform(0, 2 * np.pi, k)
        self.rng = rng

    @property
    def d(self) -> int:
        return self.spec.h * self.spec.w

    def background(self, t: int) -> np.ndarray:
        a = self.amp * np.sin(2 * np.pi * t / self.period + self.phase)
        return (self.mean + self.P @ a).astype(np.float32)

    def noise(self) -> np.ndarray:
        return self.spec.sigma * self.rng.standard_normal(self.d, dtype=np.float32)


def square_support(spec: SceneSpec, side: int) -> np.ndarray:
    om = np.zeros((spec.h, spec.w), bool)
    r0, c0 = spec.h // 2 - side // 2, spec.w // 2 - side // 2
    om[r0:r0 + side, c0:c0 + side] = True
    return om


# ----------------------------------------------------------------------- estimators

class ExactWindowPCA:
    """Exact rank-``rank_max`` SVD of the weighted window [√f^j c_{t−j}], j < L.

    Same interface as :class:`RobustSubspace` for the parts the experiments use
    (``project``, ``update``, ``U``, ``s``, ``rank``, ``noise``). The Gram matrix
    of the stored columns is updated incrementally (one d×L product per frame),
    so the cost is O(dL + L³) per frame.
    """

    def __init__(self, dim: int, *, forgetting: float, rank_max: int = 6, kappa: float = 2.5,
                 rank_margin: float = 1.5, inner_iters: int = 2, window: int | None = None) -> None:
        self.dim, self.forgetting, self.rank_max = dim, forgetting, rank_max
        self.kappa, self.rank_margin, self.inner_iters = kappa, rank_margin, inner_iters
        self.L = window or int(math.ceil(8.0 / (1.0 - forgetting)))      # f^L ≈ e^{-8}
        self.C = np.zeros((dim, self.L))
        self.G = np.zeros((self.L, self.L))
        self.age = np.full(self.L, -1)       # -1: empty slot; otherwise frames since stored
        self.head = 0
        self.prox = get_prox("soft")
        self.noise = float("nan")
        self._noise_samples = 0
        self.U = np.zeros((dim, 0))
        self.s = np.zeros(0)

    @property
    def n_eff(self) -> float:
        return 1.0 / (1.0 - self.forgetting)

    @property
    def rank(self) -> int:
        if self.s.size == 0 or not np.isfinite(self.noise):
            return min(1, self.s.size)
        edge = self.rank_margin * noise_singular_edge(self.noise, self.dim, self.n_eff)
        return max(1, int(np.count_nonzero(self.s > edge)))

    def push(self, c: np.ndarray) -> None:
        c = np.asarray(c, np.float64)
        j = self.head
        self.C[:, j] = c
        g = self.C.T @ c
        self.G[j, :] = g
        self.G[:, j] = g
        self.age[self.age >= 0] += 1
        self.age[j] = 0
        self.head = (j + 1) % self.L
        self._decompose()

    def _decompose(self) -> None:
        live = self.age >= 0
        wsq = np.where(live, np.sqrt(self.forgetting ** np.maximum(self.age, 0)), 0.0)
        K = wsq[:, None] * self.G * wsq[None, :]
        lam, V = np.linalg.eigh(K)
        order = np.argsort(lam)[::-1][: self.rank_max]
        lam, V = np.maximum(lam[order], 0.0), V[:, order]
        keep = lam > 1e-12 * max(lam[0], 1e-300)
        lam, V = lam[keep], V[:, keep]
        s = np.sqrt(lam)
        self.U = (self.C @ (wsq[:, None] * V)) / s
        self.s = s

    def project(self, x: np.ndarray):
        x = np.asarray(x, np.float64)
        r = self.rank
        Ur = self.U[:, :r]
        s = None
        for _ in range(self.inner_iters):
            y = x if s is None else x - s
            v = Ur.T @ y
            b = Ur @ v
            e = x - b
            sigma = robust_sigma(e, 4)
            s = self.prox(e, self.kappa * sigma)
        return _Proj(b, e, s, sigma, v)

    def update(self, x: np.ndarray, proj, protect: np.ndarray | None = None, raw: np.ndarray | None = None) -> None:
        x = np.asarray(x, np.float64)
        c = x - proj.sparse
        if raw is not None and raw.any():
            c[raw] = x[raw]
        if protect is not None and protect.any():
            c[protect] = proj.background[protect]
        a = max(1.0 / (self._noise_samples + 1), 1.0 - self.forgetting)
        self._noise_samples += 1
        self.noise = proj.sigma if not np.isfinite(self.noise) else (1 - a) * self.noise + a * proj.sigma
        self.push(c)


@dataclass
class _Proj:
    background: np.ndarray
    residual: np.ndarray
    sparse: np.ndarray
    sigma: float
    coeffs: np.ndarray


def make_estimator(kind: str, d: int, f: float, seed_frames: np.ndarray, sigma: float):
    """Build an estimator warm-started from clean frames (columns of ``seed_frames``)."""
    if kind == "implemented":
        est = RobustSubspace(d, rank_max=6, forgetting=f, kappa=2.5, prox="soft", rank_margin=1.5)
        U, s, _ = np.linalg.svd(seed_frames.astype(np.float64), full_matrices=False)
        est.seed(U[:, :6], s[:6] * math.sqrt(est.n_eff / seed_frames.shape[1]), sigma)
        return est
    if kind == "ideal":
        est = ExactWindowPCA(d, forgetting=f)
        for j in range(seed_frames.shape[1]):
            est.push(seed_frames[:, j])
        est.noise, est._noise_samples = sigma, 8
        return est
    raise ValueError(kind)


# ------------------------------------------------------------------- the cleaning step

class Cleaner:
    """Cleaning operators of the proposal: soft, impute (+ halo), impute + release."""

    def __init__(self, op: str, shape: tuple[int, int], release: int = 0, kappa: float = 2.5) -> None:
        if op not in ("soft", "impute", "release"):
            raise ValueError(op)
        self.op, self.shape, self.release, self.kappa = op, shape, release, kappa
        self.age = np.zeros(shape, np.int32)

    def __call__(self, est, x: np.ndarray, proj) -> None:
        if self.op == "soft":
            est.update(x, proj)
            return
        e = proj.residual.reshape(self.shape)
        out = np.abs(e) > self.kappa * proj.sigma
        self.age = np.where(out, self.age + 1, 0).astype(np.int32)
        stale = (self.age > self.release) if self.op == "release" else np.zeros_like(out)
        imputed = dilate(out, 1) & ~stale
        est.update(x, proj, imputed.reshape(-1), raw=stale.reshape(-1) if stale.any() else None)


def leverage(est, proj) -> float:
    r = proj.coeffs.size
    if r == 0:
        return 0.0
    return float(np.sum(np.asarray(proj.coeffs, np.float64) ** 2 / np.asarray(est.s[:r], np.float64) ** 2))


# --------------------------------------------------------------------------- predictors

def predict_scalar(h: np.ndarray, contrast: float, op: str, kappa: float = 2.5, release: int = 0) -> tuple[int, np.ndarray]:
    """Scalar leverage law. Returns (absorption frame or -1, predicted gain trace) in σ units.

    soft: innovation κ while the residual exceeds κ, then the residual itself;
    raw (release): no innovation for ``release`` frames (imputed), then the residual.
    """
    g = np.zeros(h.size + 1)
    below = 0
    for k in range(h.size):
        resid = contrast - g[k]
        if op == "soft":
            innov = kappa if resid > kappa else resid
        else:
            innov = 0.0 if k < release else resid
        g[k + 1] = g[k] + h[k] * innov
        below = below + 1 if contrast - g[k] < K_DET else 0
        if below >= HOLD:
            return k - HOLD + 1, g[: k + 2]
    return -1, g


def predict_rls(Z: np.ndarray, R0: np.ndarray, f: float, contrast: float, op: str, kappa: float = 2.5,
                release: int = 0) -> tuple[int, np.ndarray]:
    """Vector RLS law on fixed-basis coefficients ``Z`` (frames × r) after the onset.

    ``R0`` is the information matrix Σ_j f^j z_j z_jᵀ at the onset; in the
    model's own basis it is diag(s_1², …, s_r²). The target pixel's extra
    loading Δβ starts at 0; its fit excess is δ_k = Δβᵀ z_k.
    """
    R = np.array(R0, dtype=np.float64)
    db = np.zeros(R.shape[0])
    g = np.zeros(Z.shape[0])
    below = 0
    for k, z in enumerate(Z):
        delta = float(db @ z)                 # fit excess on the target pixel before this update
        g[k] = delta
        resid = contrast - delta
        if op == "soft":
            innov = kappa if resid > kappa else resid
        else:
            innov = 0.0 if k < release else resid
        R = f * R + np.outer(z, z)
        db = db + np.linalg.solve(R, z) * innov
        below = below + 1 if resid < K_DET else 0
        if below >= HOLD:
            return k - HOLD + 1, g[: k + 1]
    return -1, g
