"""The vision-model contract.

A model is described by a :class:`ModelCard` — what it can do, what it
costs — and implements one method, :meth:`VisionModel.infer`, on a batch of
image crops. The scheduler reasons only about cards and measured latencies;
it never knows which network is behind them. That is the difference from
the earlier releases, whose control logic was written in terms of specific
products (``SAM3``, ``YOLOE``, ``RF_DETR`` …) and had to change whenever the
model landscape did.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..types import BBox, Detection


@dataclass(frozen=True, slots=True)
class ModelCard:
    name: str
    tasks: frozenset[str] = frozenset({"detect"})   # detect | segment | classify
    labels: tuple[str, ...] | None = None           # None: open vocabulary / unknown until loaded
    input_size: int = 640                           # square side the network sees
    nominal_ms: float = 50.0                        # cost per call before anything was measured
    batched: bool = False                           # one call can take many crops
    backend: str = "numpy"
    license: str = "unspecified"
    notes: str = ""


@dataclass(slots=True)
class Crop:
    """A region of a frame handed to a model, with what is needed to map results back."""

    image: np.ndarray                 # RGB uint8, the region only
    box: BBox                         # where the region sits in the frame (full-resolution pixels)
    frame_index: int
    meta: dict[str, Any] = field(default_factory=dict)   # the frame's metadata (read-only)


class VisionModel(ABC):
    card: ModelCard

    def load(self) -> None:
        """Acquire weights and sessions. Called once, before the first ``infer``."""

    @abstractmethod
    def infer(self, crops: list[Crop]) -> list[list[Detection]]:
        """Detections per crop, boxes in *crop* pixel coordinates."""

    def close(self) -> None:
        """Release sessions and accelerator memory."""

    @classmethod
    def available(cls) -> tuple[bool, str]:
        return True, ""


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = 0.5, limit: int = 300) -> np.ndarray:
    """Greedy non-maximum suppression; returns kept indices, best first."""
    order = np.argsort(-scores)
    keep: list[int] = []
    x1, y1, x2, y2 = boxes.T
    area = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    while order.size and len(keep) < limit:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        overlap = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[overlap <= iou]
    return np.array(keep, dtype=np.int64)
