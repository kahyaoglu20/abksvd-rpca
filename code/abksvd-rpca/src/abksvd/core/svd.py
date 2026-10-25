"""Partial SVD backends.

Robust PCA spends nearly all of its time in one operation: the top singular
triplets of a matrix that changes a little between calls. Which algorithm is
fastest depends on the matrix *shape*, so the choice is a strategy, not a
hard-coded call:

``gram``   The snapshot method. For a tall-and-skinny ``m × n`` matrix
           (pixels × frames, ``n`` ≲ 100) the ``n × n`` Gram matrix holds all
           the information; one BLAS ``syrk`` plus a tiny eigendecomposition
           beats any iterative method. Accurate for singular values above
           ``√ε·σ₁`` — exactly the ones a thresholding step keeps.

``krylov`` Randomised block Krylov iteration with *adaptive depth* and *warm
           starts*: the "ABK" of ABKSVD, done properly. Depth grows only until
           the leading Ritz values stop moving, and the previous call's right
           singular vectors seed the next call, so inside an IALM loop one
           expansion is usually enough.

``exact``  LAPACK ``gesdd``; the reference the others are tested against.

``auto``   ``gram`` when the short side is ≤ 128, otherwise ``krylov``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class PartialSVD:
    U: np.ndarray        # m × k, orthonormal columns
    s: np.ndarray        # k, descending
    Vt: np.ndarray       # k × n, orthonormal rows
    method: str
    passes: int = 1      # Krylov expansions used (1 for direct methods)
    info: dict = field(default_factory=dict)

    @property
    def k(self) -> int:
        return int(self.s.size)


def svd_exact(A: np.ndarray, k: int) -> PartialSVD:
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    k = min(k, s.size)
    return PartialSVD(U[:, :k], s[:k], Vt[:k], "exact")


def svd_gram(A: np.ndarray, k: int) -> PartialSVD:
    """Top-``k`` SVD through the Gram matrix of the short side."""
    m, n = A.shape
    transpose = m < n
    B = A.conj().T if transpose else A                # tall: rows ≥ cols
    wide = np.complex128 if np.iscomplexobj(B) else np.float64
    Bw = B.astype(wide, copy=False)
    G = Bw.conj().T @ Bw                              # small Hermitian matrix, accumulated in double
    w, V = np.linalg.eigh(G)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    s = np.sqrt(np.maximum(w, 0.0))
    # Components below √ε·σ₁ are numerically meaningless in the Gram form.
    floor = s[0] * np.sqrt(np.finfo(np.float64).eps) if s.size else 0.0
    k = int(min(k, np.count_nonzero(s > floor)))
    s, V = s[:k], V[:, :k].astype(B.dtype, copy=False)
    W = (B @ V) / s.astype(B.real.dtype, copy=False)   # the other side's singular vectors
    if transpose:
        # B = W S Vᴴ, so A = Bᴴ = V S Wᴴ.
        return PartialSVD(V, s, W.conj().T, "gram")
    return PartialSVD(W, s, V.conj().T, "gram")


class BlockKrylovSVD:
    """Randomised block Krylov SVD with adaptive depth and warm starts.

    The Krylov space ``span{AΩ, (AAᴴ)AΩ, (AAᴴ)²AΩ, …}`` is expanded one block
    at a time. After each expansion a Rayleigh–Ritz step gives the current
    top-``k`` estimates; expansion stops as soon as their relative change is
    below ``tol`` (or at ``depth_max``). Convergence speed is governed by the
    gap ``σ_k/σ_{k+1}``: well-separated spectra stop after one block, hard
    ones earn more depth. That is the adaptive behaviour the earlier release
    approximated with hand-tuned spectral-gap thresholds.

    Each expansion costs two passes over ``A``; the product ``Aᴴ Q_j`` is
    reused both for the Ritz projection and for the next block.
    """

    def __init__(self, oversample: int = 8, depth_max: int = 6, tol: float = 1e-3,
                 seed: int | None = 0) -> None:
        if oversample < 0 or depth_max < 1:
            raise ValueError("oversample must be >= 0 and depth_max >= 1")
        self.oversample = int(oversample)
        self.depth_max = int(depth_max)
        self.tol = float(tol)
        self.rng = np.random.default_rng(seed)

    def __call__(self, A: np.ndarray, k: int, warm: np.ndarray | None = None) -> PartialSVD:
        m, n = A.shape
        k = max(1, min(int(k), m, n))
        width = min(k + self.oversample, m, n)

        omega = self._start_block(n, width, A.dtype, warm)
        Q = _orth(A @ omega)
        blocks = [Q]
        W = A.conj().T @ Q                     # n × width, reused below
        rows = [W.conj().T]                    # Ritz projection B = Qᴴ A, grown blockwise
        prev = None
        depth = 1
        while True:
            B = np.vstack(rows)
            Ub, s, Vt = np.linalg.svd(B, full_matrices=False)
            top = s[:k]
            if prev is not None and np.max(np.abs(top - prev)) <= self.tol * max(top[0], 1e-30):
                break
            if depth >= self.depth_max or sum(b.shape[1] for b in blocks) + width > min(m, n):
                break
            prev = top
            Qn = _expand(A @ W, np.hstack(blocks))   # next Krylov block
            if Qn is None:                           # Krylov space exhausted: answer is exact
                break
            blocks.append(Qn)
            W = A.conj().T @ Qn
            rows.append(W.conj().T)
            depth += 1

        basis = np.hstack(blocks)
        U = basis @ Ub[:, :k]
        return PartialSVD(U, s[:k], Vt[:k], "krylov", passes=depth)

    def _start_block(self, n: int, width: int, dtype, warm: np.ndarray | None) -> np.ndarray:
        dtype = np.dtype(dtype)
        real = np.float32 if dtype in (np.float32, np.complex64) else np.float64
        g = self.rng.standard_normal((n, width)).astype(real)
        if dtype.kind == "c":
            g = (g + 1j * self.rng.standard_normal((n, width)).astype(real)) / np.sqrt(2.0)
        if warm is not None and warm.shape[0] == n:
            # Previous right singular vectors are the best possible start; keep
            # random columns for the rest so new directions can still appear.
            j = min(warm.shape[1], width)
            g[:, :j] = warm[:, :j]
        return g


def _orth(Y: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(Y)
    return Q


def _expand(Z: np.ndarray, basis: np.ndarray) -> np.ndarray | None:
    """Orthonormal basis for the part of ``Z`` that is new relative to ``basis``.

    Block Gram–Schmidt run twice, then *deflation*: directions whose
    surviving norm is at rounding level carry no information, and a plain QR
    would normalise that rounding noise into vectors that are not orthogonal
    to ``basis`` (which is how Ritz values end up above the true singular
    values). Only well-supported directions are kept.
    """
    scale = float(np.max(np.linalg.norm(Z, axis=0))) if Z.size else 0.0
    if scale == 0.0:
        return None
    for _ in range(2):
        Z = Z - basis @ (basis.conj().T @ Z)
    Uz, sz, _ = np.linalg.svd(Z, full_matrices=False)
    tol = max(1e-10, 50.0 * np.finfo(Z.real.dtype).eps)
    keep = sz > tol * scale
    if not keep.any():
        return None
    Qn = Uz[:, keep]
    Qn = Qn - basis @ (basis.conj().T @ Qn)  # final clean-up pass, then re-normalise
    return _orth(Qn)


class PartialSVDSolver:
    """Shape-aware dispatcher used by the PCP solver; keeps warm-start state."""

    def __init__(self, method: str = "auto", gram_limit: int = 128, seed: int | None = 0,
                 **krylov) -> None:
        if method not in ("auto", "gram", "krylov", "exact"):
            raise ValueError(f"unknown SVD method {method!r}")
        self.method = method
        self.gram_limit = int(gram_limit)
        self.krylov = BlockKrylovSVD(seed=seed, **krylov)
        self._warm: np.ndarray | None = None

    def reset(self) -> None:
        self._warm = None

    def __call__(self, A: np.ndarray, k: int) -> PartialSVD:
        method = self.method
        if method == "auto":
            method = "gram" if min(A.shape) <= self.gram_limit else "krylov"
        if method == "gram":
            return svd_gram(A, k)
        if method == "exact":
            return svd_exact(A, k)
        out = self.krylov(A, k, warm=self._warm)
        self._warm = out.Vt.conj().T
        return out
