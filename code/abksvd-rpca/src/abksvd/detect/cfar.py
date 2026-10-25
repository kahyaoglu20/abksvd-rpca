"""Cell-averaging CFAR on a 2-D power map, via integral images.

For each cell the noise power is the mean of a square training ring around
it (a guard band excluded), and the threshold is ``α·noise`` with

    α = N · (P_fa^(−1/N) − 1)

which is exact for square-law-detected complex Gaussian noise (exponential
power) with ``N`` training cells. Ring sizes shrink at image borders and α
is recomputed per cell from the actual ``N``, so the false-alarm rate holds
up to the edge. Cost is O(H·W) regardless of window size.

Use it where noise power varies across the map (radar clutter edges, sonar
range rings). For homogeneous imaging noise the global z-threshold in
:mod:`abksvd.detect.detector` is cheaper and equivalent.
"""
from __future__ import annotations

import numpy as np


def _box_sum(P: np.ndarray, h: int, w: int, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Sums and cell counts of the (2r+1)² boxes centred on every cell, clipped at edges."""
    rows, cols = np.arange(h), np.arange(w)
    r0 = np.maximum(rows - r, 0)[:, None]
    r1 = np.minimum(rows + r + 1, h)[:, None]
    c0 = np.maximum(cols - r, 0)[None, :]
    c1 = np.minimum(cols + r + 1, w)[None, :]
    total = P[r1, c1] - P[r0, c1] - P[r1, c0] + P[r0, c0]
    return total, (r1 - r0) * (c1 - c0)


def ca_cfar(power: np.ndarray, pfa: float = 1e-4, guard: int = 2, train: int = 6
            ) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(detections, threshold)`` for a non-negative power map."""
    if not 0.0 < pfa < 1.0:
        raise ValueError("pfa must lie strictly between 0 and 1")
    if guard < 0 or train < 1:
        raise ValueError("guard must be >= 0 and train >= 1")
    power = np.asarray(power, dtype=np.float64)
    h, w = power.shape
    P = np.zeros((h + 1, w + 1))
    P[1:, 1:] = power.cumsum(0).cumsum(1)
    outer_sum, outer_n = _box_sum(P, h, w, guard + train)
    inner_sum, inner_n = _box_sum(P, h, w, guard)
    n = np.maximum(outer_n - inner_n, 1).astype(np.float64)
    noise = np.maximum(outer_sum - inner_sum, 0.0) / n
    alpha = n * (np.power(pfa, -1.0 / n) - 1.0)
    threshold = alpha * noise
    return power > threshold, threshold
