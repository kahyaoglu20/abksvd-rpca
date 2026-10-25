"""Box geometry and optimal assignment."""
from __future__ import annotations

import numpy as np

try:  # optional accelerator
    from scipy.optimize import linear_sum_assignment as _lsa
except ImportError:  # pragma: no cover - exercised on minimal installs
    _lsa = None


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of boxes ``a`` (N×4) and ``b`` (M×4), ``x1, y1, x2, y2``."""
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def assign(cost: np.ndarray, max_cost: float, use_scipy: bool = True
           ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Minimum-cost matching; pairs with ``cost > max_cost`` are never matched.

    Returns ``(matches, unmatched_rows, unmatched_cols)``. Uses the Hungarian
    algorithm when SciPy is present and a greedy cheapest-first matching
    otherwise (optimal in the uncluttered case, close to it in practice).
    """
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    if use_scipy and _lsa is not None:
        big = max_cost * 10.0 + 1.0
        rows, cols = _lsa(np.where(cost > max_cost, big, cost))
        pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] <= max_cost]
    else:
        pairs = []
        used_r, used_c = set(), set()
        flat = np.argsort(cost, axis=None)
        for f in flat:
            r, c = divmod(int(f), m)
            if cost[r, c] > max_cost:
                break
            if r not in used_r and c not in used_c:
                pairs.append((r, c))
                used_r.add(r)
                used_c.add(c)
    matched_r = {r for r, _ in pairs}
    matched_c = {c for _, c in pairs}
    return pairs, [r for r in range(n) if r not in matched_r], [c for c in range(m) if c not in matched_c]
