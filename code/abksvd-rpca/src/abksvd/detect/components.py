"""Connected-component labelling and per-blob statistics, fully vectorised.

SciPy's C labeller is used when present; the NumPy fallback propagates
minimum labels with pointer jumping, which converges in a handful of
whole-image passes for the compact blobs a detector produces.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:  # optional accelerator
    from scipy import ndimage as _ndi
except ImportError:  # pragma: no cover - exercised on minimal installs
    _ndi = None

_BIG = np.iinfo(np.int64).max


def label(mask: np.ndarray, connectivity: int = 8, use_scipy: bool = True) -> tuple[np.ndarray, int]:
    """Label connected foreground regions; returns ``(labels, count)`` with 0 = background."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    mask = np.asarray(mask, dtype=bool)
    if use_scipy and _ndi is not None:
        structure = np.ones((3, 3), bool) if connectivity == 8 else None
        labels, n = _ndi.label(mask, structure=structure)
        return labels.astype(np.int32, copy=False), int(n)
    return _label_numpy(mask, connectivity)


def _label_numpy(mask: np.ndarray, connectivity: int) -> tuple[np.ndarray, int]:
    h, w = mask.shape
    if not mask.any():
        return np.zeros((h, w), np.int32), 0
    lab = np.where(mask, np.arange(h * w, dtype=np.int64).reshape(h, w), _BIG)
    shifts = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    if connectivity == 8:
        shifts += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    pad = np.full((h + 2, w + 2), _BIG, np.int64)
    fg = np.flatnonzero(mask)
    while True:
        pad[1:-1, 1:-1] = lab
        new = lab.copy()
        for dy, dx in shifts:
            np.minimum(new, pad[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx], out=new)
        new[~mask] = _BIG
        flat = new.reshape(-1)
        for _ in range(4):                       # pointer jumping: follow labels to their roots
            flat[fg] = flat[flat[fg]]
        if np.array_equal(new, lab):
            break
        lab = new
    _, inverse = np.unique(lab.reshape(-1)[fg], return_inverse=True)
    out = np.zeros(h * w, np.int32)
    out[fg] = inverse + 1
    return out.reshape(h, w), int(inverse.max()) + 1


@dataclass(slots=True)
class Blobs:
    """Per-component statistics in work-grid coordinates (arrays of length ``n``)."""

    n: int
    area: np.ndarray
    x0: np.ndarray
    y0: np.ndarray
    x1: np.ndarray       # exclusive
    y1: np.ndarray       # exclusive
    cx: np.ndarray       # evidence-weighted centroid
    cy: np.ndarray
    var_x: np.ndarray    # evidence-weighted spatial variance
    var_y: np.ndarray
    peak: np.ndarray     # max evidence
    total: np.ndarray    # summed evidence
    energy: np.ndarray   # summed squared evidence


def blob_stats(labels: np.ndarray, n: int, weight: np.ndarray) -> Blobs:
    """Summarise each labelled region with ``weight`` (e.g. the z-score map) as evidence."""
    if n == 0:
        e = np.zeros(0)
        return Blobs(0, e, e, e, e, e, e, e, e, e, e, e, e)
    w_img = labels.shape[1]
    idx = np.flatnonzero(labels)
    lab = labels.reshape(-1)[idx]
    order = np.argsort(lab, kind="stable")
    idx, lab = idx[order], lab[order]
    ys, xs = np.divmod(idx, w_img)
    z = np.asarray(weight, dtype=np.float64).reshape(-1)[idx]
    starts = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]])

    area = np.diff(np.r_[starts, lab.size]).astype(np.float64)
    total = np.add.reduceat(z, starts)
    wsum = np.maximum(total, 1e-12)
    cx = np.add.reduceat(z * xs, starts) / wsum
    cy = np.add.reduceat(z * ys, starts) / wsum
    var_x = np.maximum(np.add.reduceat(z * xs * xs, starts) / wsum - cx * cx, 0.0)
    var_y = np.maximum(np.add.reduceat(z * ys * ys, starts) / wsum - cy * cy, 0.0)
    return Blobs(
        n=int(starts.size), area=area,
        x0=np.minimum.reduceat(xs, starts).astype(np.float64),
        y0=np.minimum.reduceat(ys, starts).astype(np.float64),
        x1=np.maximum.reduceat(xs, starts).astype(np.float64) + 1.0,
        y1=np.maximum.reduceat(ys, starts).astype(np.float64) + 1.0,
        cx=cx, cy=cy, var_x=var_x, var_y=var_y,
        peak=np.maximum.reduceat(z, starts), total=total,
        energy=np.add.reduceat(z * z, starts),
    )


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Square binary dilation by shifted ORs (no SciPy needed)."""
    if radius <= 0:
        return mask
    h, w = mask.shape
    out = np.zeros_like(mask)
    pad = np.zeros((h + 2 * radius, w + 2 * radius), bool)
    pad[radius:-radius, radius:-radius] = mask
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= pad[dy:dy + h, dx:dx + w]
    return out


def majority(mask: np.ndarray, size: int) -> np.ndarray:
    """Binary median filter: keep a pixel if most of its ``size × size`` window is set.

    Removes isolated noise detections and fills pinholes in objects without
    moving their boundaries much. Box sums from an integral image: O(pixels)
    for any window size. Windows are truncated at the border (majority of
    the cells that exist).
    """
    if size <= 1:
        return mask
    r = size // 2
    m = np.asarray(mask, np.int32)
    h, w = m.shape
    ii = np.zeros((h + 1, w + 1), np.int32)
    ii[1:, 1:] = m.cumsum(0).cumsum(1)
    y0 = np.clip(np.arange(h) - r, 0, h)
    y1 = np.clip(np.arange(h) + r + 1, 0, h)
    x0 = np.clip(np.arange(w) - r, 0, w)
    x1 = np.clip(np.arange(w) + r + 1, 0, w)
    count = ii[y1][:, x1] - ii[y0][:, x1] - ii[y1][:, x0] + ii[y0][:, x0]
    cells = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return 2 * count > cells
