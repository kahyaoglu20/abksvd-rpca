"""Principal Component Pursuit by the inexact augmented Lagrangian method.

Solves

    minimise  ‖L‖_*  +  λ ‖W ∘ S‖₁      subject to   L + S = M

with the IALM of Lin, Chen & Ma (2010). Within this system PCP is the *slow
timescale*: it bootstraps the background subspace from a short window of
frames and periodically re-anchors it. Per-frame work is done by the online
tracker in :mod:`abksvd.core.subspace`.

Implementation notes, each fixing a defect of the earlier releases:

* ``λ = c/√max(m, n)`` is dimensionless and scale-free; the problem is
  scale-equivariant (``M → aM`` gives ``L, S → aL, aS``). Multiplying λ by a
  noise level in signal units, as the previous "adaptive λ" did, broke that
  invariance and collapsed the solution on real data.
* The dual is initialised at ``Y₀ = M / max(‖M‖₂, ‖M‖_∞/λ)``, the standard
  feasible point, rather than zero; it saves several iterations.
* μ grows geometrically from ``1.25/‖M‖₂`` and is never carried across
  problems: a final μ is a terrible initial μ.
* The number of singular triplets requested is *predicted* from the previous
  iteration (Lin et al.'s rule), so partial SVDs stay small.
* An optional wall-clock budget makes the solver anytime: it returns the
  current iterate, flagged as not converged, instead of overrunning a frame.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .prox import Prox, get_prox
from .svd import PartialSVDSolver


@dataclass(slots=True)
class PCPResult:
    L: np.ndarray
    S: np.ndarray
    U: np.ndarray            # left singular vectors of L (m × rank)
    s: np.ndarray            # singular values of L
    rank: int
    iterations: int
    converged: bool
    residual: float          # ‖M − L − S‖_F / ‖M‖_F
    lam: float
    elapsed_s: float
    history: list[float] = field(default_factory=list)
    svd_passes: int = 0


def default_lambda(shape: tuple[int, int], scale: float = 1.0) -> float:
    """Candès et al.'s universal choice ``1/√max(m, n)``, optionally scaled."""
    return float(scale) / math.sqrt(max(shape))


def pcp(
    M: np.ndarray,
    *,
    lam: float | None = None,
    weights: np.ndarray | None = None,
    prox: str | Prox = "soft",
    tol: float = 1e-4,
    max_iter: int = 80,
    rho: float = 1.6,
    rank_hint: int = 4,
    svd: PartialSVDSolver | str = "auto",
    budget_s: float | None = None,
) -> PCPResult:
    """Decompose ``M`` into low-rank ``L`` plus sparse ``S``.

    ``weights`` (same shape as ``M``, positive) scales λ per entry: values
    below one make an entry *easier* to explain as sparse (e.g. inside a box
    a vision model flagged), values above one make it harder.

    ``tol=1e-4`` is deliberate: imaging residuals at that level are far below
    sensor noise, and every further decade costs iterations an edge device
    does not have.
    """
    t0 = time.perf_counter()
    if M.ndim != 2 or min(M.shape) < 2:
        raise ValueError(f"PCP needs a 2-D matrix with both sides >= 2, got shape {M.shape}")
    if rho <= 1.0:
        raise ValueError("rho must exceed 1")
    m, n = M.shape
    lam = default_lambda(M.shape) if lam is None else float(lam)
    shrink = get_prox(prox) if isinstance(prox, str) else prox
    solver = svd if isinstance(svd, PartialSVDSolver) else PartialSVDSolver(svd)
    solver.reset()
    thresh_map = lam if weights is None else lam * np.asarray(weights, dtype=M.real.dtype)

    norm_fro = float(np.linalg.norm(M))
    if norm_fro == 0.0:
        z = np.zeros_like(M)
        return PCPResult(z, z.copy(), np.zeros((m, 0), M.dtype), np.zeros(0), 0, 0, True, 0.0,
                         lam, time.perf_counter() - t0)

    norm_two = float(solver(M, 1).s[0])
    norm_inf = float(np.max(np.abs(M))) / lam
    Y = M / max(norm_two, norm_inf)
    mu = 1.25 / norm_two
    mu_max = mu * 1e7
    S = np.zeros_like(M)
    L = np.zeros_like(M)
    U = np.zeros((m, 0), M.dtype)
    s_kept = np.zeros(0)
    k = max(1, min(int(rank_hint) + 1, min(m, n)))
    history: list[float] = []
    passes = 0
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        # L-step: singular value thresholding of  M − S + Y/μ.
        part = solver(M - S + Y / mu, k)
        passes += part.passes
        keep = part.s > 1.0 / mu
        r = int(np.count_nonzero(keep))
        s_kept = part.s[keep] - 1.0 / mu
        U = part.U[:, keep]
        L = (U * s_kept.astype(U.real.dtype)) @ part.Vt[keep]
        # Predict how many triplets the next call needs (Lin et al., 2010).
        k = min(r + 1, min(m, n)) if r < k else min(r + max(1, round(0.05 * min(m, n))), min(m, n))

        # S-step: proximal map of the (weighted) sparsity penalty.
        S = shrink(M - L + Y / mu, thresh_map / mu)

        Z = M - L - S
        Y += mu * Z
        mu = min(mu * rho, mu_max)

        res = float(np.linalg.norm(Z)) / norm_fro
        history.append(res)
        if res < tol:
            converged = True
            break
        if budget_s is not None and time.perf_counter() - t0 > budget_s:
            break

    return PCPResult(
        L=L, S=S, U=U, s=s_kept, rank=int(s_kept.size), iterations=it, converged=converged,
        residual=history[-1] if history else 0.0, lam=lam,
        elapsed_s=time.perf_counter() - t0, history=history, svd_passes=passes,
    )
