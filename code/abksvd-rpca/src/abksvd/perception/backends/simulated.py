"""A stand-in vision model for development, testing and demonstrations.

**It is not a detector.** It reads the ground truth that synthetic sources
attach to each frame and reports it back through a realistic error model:
size-dependent recall, box jitter, label confusion, occasional false alarms
and a configurable inference latency. That makes it possible to develop and
measure the scheduler, fusion, tracker feedback and governor end to end —
on any machine, without weights — and to see in the GUI what a real model
would be asked to do. On real sensors (no ground truth) it reports nothing.
"""
from __future__ import annotations

import time

import numpy as np

from ...registry import MODELS
from ...types import Detection, DetectionSource
from ..model import Crop, ModelCard, VisionModel


@MODELS.register("simulated")
class SimulatedDetector(VisionModel):
    def __init__(self, latency_ms: float = 25.0, recall: float = 0.92, min_size: float = 4.0,
                 jitter: float = 0.06, confusion: float = 0.03, false_alarm_rate: float = 0.02,
                 sleep: bool = True, seed: int = 3, name: str = "simulated-detector") -> None:
        self.latency_ms = float(latency_ms)
        self.recall = float(recall)
        self.min_size = float(min_size)
        self.jitter = float(jitter)
        self.confusion = float(confusion)
        self.false_alarm_rate = float(false_alarm_rate)
        self.sleep = bool(sleep)
        self.rng = np.random.default_rng(seed)
        self.card = ModelCard(name=name, labels=("person", "vehicle", "drone", "target"), input_size=320,
                              nominal_ms=self.latency_ms, backend="simulation",
                              notes="ground-truth driven stand-in; not a real model")

    def infer(self, crops: list[Crop]) -> list[list[Detection]]:
        t0 = time.perf_counter()
        out = [self._one(c) for c in crops]
        if self.sleep:
            remaining = self.latency_ms * len(crops) / 1e3 - (time.perf_counter() - t0)
            if remaining > 0:
                time.sleep(remaining)
        return out

    def _one(self, crop: Crop) -> list[Detection]:
        rng = self.rng
        x0, y0, x1, y1 = crop.box
        dets: list[Detection] = []
        labels = self.card.labels or ("object",)
        for obj in crop.meta.get("objects", ()):
            bx0, by0, bx1, by1 = obj["bbox"]
            area = max(bx1 - bx0, 0) * max(by1 - by0, 0)
            ix = max(0.0, min(bx1, x1) - max(bx0, x0)) * max(0.0, min(by1, y1) - max(by0, y0))
            if area <= 0 or ix < 0.5 * area:
                continue
            size = min(bx1 - bx0, by1 - by0)
            p = self.recall * min(1.0, size / (2.0 * self.min_size)) if size < 2 * self.min_size else self.recall
            if rng.random() > p:
                continue
            w, h = bx1 - bx0, by1 - by0
            j = rng.normal(0.0, self.jitter, 4) * np.array([w, h, w, h])
            box = (bx0 - x0 + j[0], by0 - y0 + j[1], bx1 - x0 + j[2], by1 - y0 + j[3])
            label = obj.get("label", "object")
            if rng.random() < self.confusion:
                label = str(rng.choice(labels))
            score = float(np.clip(rng.normal(0.82, 0.08), 0.35, 0.99))
            dets.append(Detection(box, score, DetectionSource.AI, label=label, label_score=score,
                                  model=self.card.name))
        if rng.random() < self.false_alarm_rate:
            cw, ch = x1 - x0, y1 - y0
            s = rng.uniform(0.1, 0.3) * min(cw, ch)
            cx, cy = rng.uniform(s, max(cw - s, s + 1)), rng.uniform(s, max(ch - s, s + 1))
            score = float(rng.uniform(0.3, 0.55))
            dets.append(Detection((cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2), score, DetectionSource.AI,
                                  label=str(rng.choice(labels)), label_score=score, model=self.card.name))
        return dets
