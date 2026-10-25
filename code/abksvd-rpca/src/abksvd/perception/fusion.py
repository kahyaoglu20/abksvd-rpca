"""Late fusion of motion evidence and model detections.

A motion blob and a model box that overlap are one object: the model
contributes extent and identity, the blob contributes its statistical
significance, and the confidences combine as independent evidence
(``1 − (1 − p_motion)(1 − p_model)``). Unmatched model boxes are kept when
confident — they are how stationary objects enter the tracker. Unmatched
blobs are kept as motion detections; the tracker decides whether they persist.
"""
from __future__ import annotations

import numpy as np

from ..track.assignment import assign, iou_matrix
from ..types import Detection, DetectionSource


def _center_inside(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``[i, j]``: centre of motion box i lies inside model box j (small blobs vs large boxes)."""
    cx = 0.5 * (a[:, 0] + a[:, 2])[:, None]
    cy = 0.5 * (a[:, 1] + a[:, 3])[:, None]
    return (cx >= b[None, :, 0]) & (cx <= b[None, :, 2]) & (cy >= b[None, :, 1]) & (cy <= b[None, :, 3])


def fuse(motion: list[Detection], ai: list[Detection], iou_threshold: float = 0.2,
         min_ai_score: float = 0.35) -> list[Detection]:
    if not ai:
        return list(motion)
    if not motion:
        return [d for d in ai if d.score >= min_ai_score]
    mb = np.array([d.bbox for d in motion])
    ab = np.array([d.bbox for d in ai])
    iou = iou_matrix(mb, ab)
    linked = (iou >= iou_threshold) | _center_inside(mb, ab)
    cost = np.where(linked, 1.0 - iou, np.inf)
    pairs, free_m, free_a = assign(cost, max_cost=1.0)

    out: list[Detection] = []
    for i, j in pairs:
        m, a = motion[i], ai[j]
        out.append(Detection(
            bbox=a.bbox, score=1.0 - (1.0 - m.score) * (1.0 - a.score), source=DetectionSource.FUSED,
            label=a.label, label_score=a.label_score, snr=m.snr, area=m.area, cov=None, model=a.model,
        ))
    out.extend(motion[i] for i in free_m)
    out.extend(ai[j] for j in free_a if ai[j].score >= min_ai_score)
    return out
