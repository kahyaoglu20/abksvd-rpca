"""Evaluation metrics, implemented from their definitions.

* Pixel precision / recall / F-measure for foreground masks.
* SSIM (Wang, Bovik, Sheikh & Simoncelli, 2004) with the reference 11×11
  Gaussian window (σ = 1.5) and constants K₁ = 0.01, K₂ = 0.03.
* CLEAR-MOT (Bernardin & Stiefelhagen, 2008): MOTA, MOTP and identity
  switches, with per-frame optimal matching that keeps previous
  correspondences when still valid.
* IDF1 (Ristani et al., 2016): identity-level F-score from a global
  one-to-one mapping between ground-truth and hypothesis identities.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..track.assignment import assign, iou_matrix


def mask_scores(pred: np.ndarray, truth: np.ndarray) -> tuple[int, int, int]:
    """``(tp, fp, fn)`` pixel counts."""
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    return int(np.sum(pred & truth)), int(np.sum(pred & ~truth)), int(np.sum(~pred & truth))


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _gauss_filter(img: np.ndarray, sigma: float = 1.5, radius: int = 5) -> np.ndarray:
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    # 'valid' separable convolution, as in the reference implementation.
    tmp = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 1, img)
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, tmp)


def ssim(a: np.ndarray, b: np.ndarray, data_range: float | None = None) -> float:
    """Mean structural similarity of two single-channel images."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape or a.ndim != 2 or min(a.shape) < 11:
        raise ValueError("ssim needs two equally sized 2-D images of at least 11×11")
    L = data_range if data_range is not None else max(float(a.max() - a.min()), float(b.max() - b.min()), 1e-12)
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mu_a, mu_b = _gauss_filter(a), _gauss_filter(b)
    saa = _gauss_filter(a * a) - mu_a ** 2
    sbb = _gauss_filter(b * b) - mu_b ** 2
    sab = _gauss_filter(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * sab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2)
    return float(np.mean(num / den))


@dataclass
class MOTAccumulator:
    """Accumulate per-frame ground truth and hypotheses; read CLEAR-MOT and IDF1 at the end."""

    iou_threshold: float = 0.2
    gt_count: int = 0
    hyp_count: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    id_switches: int = 0
    iou_sum: float = 0.0
    frames: int = 0
    _last: dict[int, int] = field(default_factory=dict)            # gt id → hyp id last matched
    _pairs: dict[tuple[int, int], int] = field(default_factory=dict)
    _gt_ids: dict[int, int] = field(default_factory=dict)          # occurrences per id
    _hyp_ids: dict[int, int] = field(default_factory=dict)

    def update(self, gt: list[tuple[int, tuple]], hyp: list[tuple[int, tuple]]) -> None:
        self.frames += 1
        self.gt_count += len(gt)
        self.hyp_count += len(hyp)
        for g, _ in gt:
            self._gt_ids[g] = self._gt_ids.get(g, 0) + 1
        for h, _ in hyp:
            self._hyp_ids[h] = self._hyp_ids.get(h, 0) + 1
        if not gt or not hyp:
            self.fn += len(gt)
            self.fp += len(hyp)
            return
        iou = iou_matrix(np.array([b for _, b in gt], float), np.array([b for _, b in hyp], float))
        cost = np.where(iou >= self.iou_threshold, 1.0 - iou, np.inf)
        # CLEAR-MOT: keep last frame's correspondences when they are still valid.
        hyp_index = {h: j for j, (h, _) in enumerate(hyp)}
        for i, (g, _) in enumerate(gt):
            j = hyp_index.get(self._last.get(g, -1))
            if j is not None and np.isfinite(cost[i, j]):
                cost[i, j] -= 1.0                      # strong preference, still a valid matching cost
        pairs, free_g, free_h = assign(cost, max_cost=1.0)
        for i, j in pairs:
            g, h = gt[i][0], hyp[j][0]
            if g in self._last and self._last[g] != h:
                self.id_switches += 1
            self._last[g] = h
            self.tp += 1
            self.iou_sum += float(iou[i, j])
            self._pairs[(g, h)] = self._pairs.get((g, h), 0) + 1
        self.fn += len(free_g)
        self.fp += len(free_h)

    @property
    def mota(self) -> float:
        return 1.0 - (self.fn + self.fp + self.id_switches) / max(self.gt_count, 1)

    @property
    def motp(self) -> float:
        return self.iou_sum / max(self.tp, 1)

    @property
    def idf1(self) -> float:
        """Identity F1 from the optimal one-to-one gt↔hyp identity mapping."""
        if not self._pairs:
            return 0.0
        g_ids, h_ids = sorted(self._gt_ids), sorted(self._hyp_ids)
        gi = {g: i for i, g in enumerate(g_ids)}
        hi = {h: j for j, h in enumerate(h_ids)}
        counts = np.zeros((len(g_ids), len(h_ids)))
        for (g, h), c in self._pairs.items():
            counts[gi[g], hi[h]] = c
        top = counts.max() + 1.0
        pairs, _, _ = assign(top - counts, max_cost=top)
        idtp = sum(counts[i, j] for i, j in pairs)
        return float(2.0 * idtp / max(self.gt_count + self.hyp_count, 1))

    def summary(self) -> dict[str, float]:
        return {"MOTA": self.mota, "MOTP": self.motp, "IDF1": self.idf1, "IDSW": float(self.id_switches),
                "FP": float(self.fp), "FN": float(self.fn), "GT": float(self.gt_count)}
