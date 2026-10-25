"""From background residual to scored detections.

The residual ``e = x − b`` is normalised by the robust noise scale into a
z-score map, thresholded at a level fixed by the requested per-pixel false
alarm rate, grouped into blobs and scored.

Two choices here differ from the earlier releases on purpose:

* Detection runs on the **residual**, not on the soft-thresholded sparse
  component. ``S`` is exactly zero almost everywhere, so a CFAR on ``|S|``
  estimates its noise floor as zero and fires on every surviving pixel.
* Scores are **significance**, not decoration: a blob's matched-filter
  z-score ``max(peak, Σz/√area)`` is converted to the probability that no
  noise-only pixel in the whole grid would reach it (Bonferroni bound). A
  score of 0.9 means the same thing on a webcam and on a radar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.noise import gaussian_threshold
from ..types import Detection, DetectionSource
from .cfar import ca_cfar
from .components import blob_stats, dilate, label, majority


@dataclass(slots=True)
class DetectorConfig:
    method: str = "threshold"     # "threshold" (global z) or "cfar" (local CA-CFAR on z²)
    pfa: float = 1e-4             # per-pixel false-alarm probability under the noise model
    polarity: str = "both"        # "both", "positive" (hot/bright), "negative" (cold/dark)
    min_area: int = 1             # work-grid pixels a blob needs to be reported
    merge_radius: int = 1         # fragments closer than this (grid px) form one blob
    connectivity: int = 8
    cfar_guard: int = 2
    cfar_train: int = 6
    max_blobs: int = 64           # keep the most significant ones if a frame explodes
    median: int = 0               # majority-vote window on the mask (odd, grid px); 0 or 1: off

    def validate(self) -> None:
        if self.method not in ("threshold", "cfar"):
            raise ValueError("detect.method must be 'threshold' or 'cfar'")
        if self.polarity not in ("both", "positive", "negative"):
            raise ValueError("detect.polarity must be 'both', 'positive' or 'negative'")
        if not 0.0 < self.pfa < 0.5:
            raise ValueError("detect.pfa must lie in (0, 0.5)")
        if self.min_area < 1 or self.max_blobs < 1:
            raise ValueError("detect.min_area and detect.max_blobs must be >= 1")
        if self.median < 0 or (self.median > 1 and self.median % 2 == 0):
            raise ValueError("detect.median must be 0 or an odd window size")


@dataclass(slots=True)
class MotionResult:
    detections: list[Detection]
    evidence: np.ndarray          # z-score map (work grid), ≥ 0
    mask: np.ndarray              # pixels above threshold
    kappa: float

    @property
    def foreground_fraction(self) -> float:
        return float(self.mask.mean()) if self.mask.size else 0.0


class MotionDetector:
    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.config.validate()
        self.two_sided = self.config.polarity == "both"
        self.kappa = gaussian_threshold(self.config.pfa, self.two_sided)

    def evidence(self, residual: np.ndarray, sigma: float | np.ndarray) -> np.ndarray:
        """Non-negative z-score map in the configured polarity (``sigma``: scalar or per-pixel)."""
        inv = 1.0 / np.maximum(sigma, 1e-12)
        if np.iscomplexobj(residual):
            return (np.abs(residual) * inv).astype(np.float32)
        if self.config.polarity == "positive":
            return (np.maximum(residual, 0) * inv).astype(np.float32)
        if self.config.polarity == "negative":
            return (np.maximum(-residual, 0) * inv).astype(np.float32)
        return (np.abs(residual) * inv).astype(np.float32)

    def detect(self, residual: np.ndarray, sigma: float | np.ndarray, scale: tuple[float, float] = (1.0, 1.0)
               ) -> MotionResult:
        """Detect blobs in a work-grid residual; boxes come back in full-resolution pixels."""
        cfg = self.config
        z = self.evidence(residual, sigma)
        complex_ = np.iscomplexobj(residual)
        # |e|/σ of circular complex noise is Rayleigh: P(|e|/σ > κ) = exp(−κ²/2).
        kappa = math.sqrt(-2.0 * math.log(cfg.pfa)) if complex_ else self.kappa
        if cfg.method == "cfar":
            mask, _ = ca_cfar(z.astype(np.float64) ** 2, cfg.pfa, cfg.cfar_guard, cfg.cfar_train)
        else:
            mask = z > kappa
        if cfg.median > 1:
            mask = majority(mask, cfg.median)

        grouped = dilate(mask, cfg.merge_radius) if cfg.merge_radius > 0 else mask
        labels, n = label(grouped, cfg.connectivity)
        labels = np.where(mask, labels, 0)          # merged labels, honest pixel support
        stats = blob_stats(labels, n, z)
        return MotionResult(self._to_detections(stats, z.size, scale, complex_), z, mask, kappa)

    def _to_detections(self, b, cells: int, scale: tuple[float, float], complex_: bool
                       ) -> list[Detection]:
        if b.n == 0:
            return []
        keep = np.flatnonzero(b.area >= self.config.min_area)
        z_eff = np.maximum(b.peak[keep], b.total[keep] / np.sqrt(b.area[keep]))
        scores = np.array([self._significance(z, cells, complex_) for z in z_eff])
        order = np.argsort(-scores)[: self.config.max_blobs]
        sx, sy = scale
        out: list[Detection] = []
        for j in order:
            i = keep[j]
            # Centroid uncertainty: spatial spread over collected evidence, plus grid quantisation.
            vx = b.var_x[i] / max(b.energy[i], 1.0) + 1.0 / 12.0
            vy = b.var_y[i] / max(b.energy[i], 1.0) + 1.0 / 12.0
            out.append(Detection(
                bbox=(b.x0[i] * sx, b.y0[i] * sy, b.x1[i] * sx, b.y1[i] * sy),
                score=float(scores[j]),
                source=DetectionSource.MOTION,
                snr=float(z_eff[j]),
                area=float(b.area[i] * sx * sy),
                cov=np.diag([vx * sx * sx, vy * sy * sy]),
            ))
        return out

    def _significance(self, z: float, cells: int, complex_: bool = False) -> float:
        if complex_:
            tail = math.exp(-0.5 * z * z)              # Rayleigh tail
        else:
            tail = math.erfc(z / math.sqrt(2.0))       # P(|N| > z)
            if not self.two_sided:
                tail *= 0.5
        return float(min(1.0, max(0.0, 1.0 - cells * tail)))
