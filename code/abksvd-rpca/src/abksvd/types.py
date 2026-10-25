"""Value types that flow between pipeline stages.

They are deliberately plain: slotted dataclasses with NumPy payloads, no
behaviour beyond small conveniences. Every stage consumes and produces these,
which is what lets a stage be replaced without touching its neighbours.

Coordinates: all boxes are ``(x1, y1, x2, y2)`` in *sensor pixels* of the
full-resolution frame, half-open on the right/bottom edge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

BBox = tuple[float, float, float, float]


@dataclass(slots=True)
class Frame:
    """One sample from a sensor.

    ``data`` is whatever the sensor natively produces: an ``H×W`` or
    ``H×W×C`` image, a complex range–Doppler map, an ``N×K`` point array.
    Turning it into a 2-D signal image is the job of a :mod:`modality
    <abksvd.sensors.modalities>`, not of the source.
    """

    data: np.ndarray
    timestamp: float
    index: int
    modality: str
    meta: dict[str, Any] = field(default_factory=dict)


class DetectionSource(str, Enum):
    MOTION = "motion"   # statistical evidence from the background residual
    AI = "ai"           # a vision model
    FUSED = "fused"     # both agreed


@dataclass(slots=True)
class Detection:
    bbox: BBox
    score: float                       # confidence that something is there, in [0, 1]
    source: DetectionSource
    label: str | None = None           # semantic class, if any model provided one
    label_score: float = 0.0
    snr: float = 0.0                   # peak residual z-score (motion evidence)
    area: float = 0.0                  # supporting pixels, full-resolution units
    cov: np.ndarray | None = None      # 2×2 centre covariance, pixels²
    model: str | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    @property
    def size(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return x2 - x1, y2 - y1


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    COASTING = "coasting"
    REJECTED = "rejected"   # vision model repeatedly found nothing there: clutter


@dataclass(slots=True, frozen=True)
class TrackView:
    """Immutable snapshot of a track, safe to hand to other threads."""

    id: int
    state: TrackState
    bbox: BBox
    velocity: tuple[float, float]      # pixels / second
    score: float
    label: str | None
    label_score: float
    age_s: float
    hits: int
    misses: int
    verified: bool | None              # None: never checked by a vision model
    moved: bool = False                # has travelled more than twice its own size since birth
    still_s: float = 0.0               # how long it has been (nearly) stationary


@dataclass(slots=True)
class SceneStats:
    """How the background model sees the scene right now."""

    rank: int = 0
    separability: float = float("nan")   # σ_{r+1}/σ_r of the background subspace; small is clean
    noise_sigma: float = float("nan")    # robust residual scale, signal units
    foreground_fraction: float = 0.0     # share of work-grid pixels above the detection threshold
    difficulty: float = 0.0              # fused 0..1 index, see BackgroundModel.difficulty
    phase: str = "bootstrap"             # bootstrap | tracking | reanchor
    grid: tuple[int, int] = (0, 0)       # work-grid shape (rows, cols)


@dataclass(slots=True)
class AIStats:
    jobs: int = 0
    rois: int = 0
    keyframe: bool = False
    spent_ms: float = 0.0
    budget_ms: float = 0.0
    skipped: str | None = None           # why nothing ran, when nothing ran
    pending: int = 0                     # async jobs still in flight


@dataclass(slots=True)
class Event:
    frame: int
    kind: str
    message: str
    severity: str = "info"               # info | warning | error


@dataclass(slots=True)
class FrameResult:
    index: int
    timestamp: float
    detections: list[Detection]
    tracks: list[TrackView]
    scene: SceneStats
    ai: AIStats
    level: int
    timings_ms: dict[str, float]
    events: list[Event] = field(default_factory=list)
    rois: list[BBox] = field(default_factory=list)
    # Work-grid layers for visualisation; filled only when requested.
    layers: dict[str, np.ndarray] = field(default_factory=dict)
    display: np.ndarray | None = None    # uint8 view of the input for operators

    @property
    def total_ms(self) -> float:
        return float(sum(self.timings_ms.values()))
