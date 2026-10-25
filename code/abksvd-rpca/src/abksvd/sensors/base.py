"""The two sensor-side contracts: a *source* produces frames, a *modality*
turns a frame into a 2-D signal image.

Keeping them apart is what makes new hardware cheap to support. A new USB
thermal camera is a new source and reuses the ``thermal`` modality; a new
radar processing chain is a new modality and reuses the file or network
sources. Nothing downstream of the modality knows which sensor it is.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..types import Frame


@dataclass(slots=True)
class SourceInfo:
    name: str
    modality: str                    # default modality for this source's frames
    fps: float                       # nominal rate; 0 if unknown
    frames: int | None = None        # None for live or endless sources
    live: bool = False               # True: real time is imposed by the device
    extra: dict[str, Any] = field(default_factory=dict)


class Source(ABC):
    """A stream of frames. Subclasses implement :meth:`_read` and set ``info``.

    Sources are context managers and iterators; ``read()`` returns ``None``
    at the end of the stream. Timestamps are seconds from stream start,
    taken from the device clock when it provides one.
    """

    info: SourceInfo

    def __init__(self) -> None:
        self._index = 0
        self._closed = False
        self._t0: float | None = None

    @abstractmethod
    def _read(self) -> tuple[np.ndarray, float | None, dict[str, Any]] | None:
        """Return ``(data, timestamp_or_None, meta)`` or ``None`` at end of stream."""

    def read(self) -> Frame | None:
        if self._closed:
            return None
        item = self._read()
        if item is None:
            return None
        data, ts, meta = item
        if ts is None:
            now = time.monotonic()
            if self._t0 is None:
                self._t0 = now
            ts = (now - self._t0) if self.info.live else self._index / max(self.info.fps, 1e-9)
        frame = Frame(data=data, timestamp=float(ts), index=self._index, modality=self.info.modality, meta=meta)
        self._index += 1
        return frame

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Source:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[Frame]:
        while (frame := self.read()) is not None:
            yield frame

    @classmethod
    def available(cls) -> tuple[bool, str]:
        return True, ""


class Modality(ABC):
    """Sensor physics in one place: how raw samples become an additive-noise signal.

    The background model assumes ``signal = low-rank background + sparse
    targets + roughly additive noise``. A modality's job is to make that
    true: a camera's luma already is; radar power is multiplicative speckle,
    so it goes to the log domain; a point cloud is binned into a bird's-eye
    grid. Modalities must never normalise per frame (e.g. min–max stretch):
    that destroys the temporal consistency the low-rank model relies on.
    Display stretching belongs in :meth:`display` only.
    """

    name: str = "generic"
    #: Overrides for :class:`~abksvd.detect.DetectorConfig` suited to the physics.
    detect_defaults: dict[str, Any] = {}
    #: Smallest meaningful residual scale in signal units (quantisation step, single count).
    noise_floor: float = 0.0

    @abstractmethod
    def signal(self, frame: Frame) -> np.ndarray:
        """2-D float32 signal image."""

    def display(self, frame: Frame) -> np.ndarray:
        """uint8 image for operators (grey or RGB); default: robust stretch of the signal."""
        return stretch_to_uint8(self.signal(frame))

    def ai_image(self, frame: Frame) -> np.ndarray | None:
        """RGB uint8 image for vision models, or ``None`` if models do not apply."""
        return None

    @classmethod
    def available(cls) -> tuple[bool, str]:
        return True, ""


def stretch_to_uint8(img: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.5,
                     stride: int = 7) -> np.ndarray:
    """Percentile contrast stretch for display (sampled percentiles: cheap on big frames)."""
    a = np.asarray(img, dtype=np.float32)
    sample = a.reshape(-1)[::stride]
    lo, hi = np.percentile(sample, [lo_pct, hi_pct]) if sample.size else (0.0, 1.0)
    scale = 255.0 / max(float(hi - lo), 1e-9)
    return np.clip((a - lo) * scale, 0, 255).astype(np.uint8)
