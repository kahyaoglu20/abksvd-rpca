"""Running scheduled jobs: synchronously, or on a worker thread.

``sync``  The frame waits for the model. Deterministic; right for offline
          analysis, tests, and boards where the model is fast.
``async`` The model runs on its own thread with a queue of one: a new plan
          is accepted only when the worker is idle, results are folded in
          whenever they arrive. The camera loop never stalls on a slow NPU,
          which is what keeps latency bounded on real hardware. Results are
          a few frames old; they are used to verify and label tracks (whose
          identity does not change in that time) and to add keyframe finds.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from ..types import Detection
from .model import Crop, VisionModel
from .scheduler import Job


@dataclass(slots=True)
class JobResult:
    job: Job
    detections: list[Detection]     # frame coordinates
    ms: float                       # wall time of this job
    frame_index: int
    error: str | None = None


def _crop(image: np.ndarray, box) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    h, w = image.shape[:2]
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(np.ceil(box[2])), w), min(int(np.ceil(box[3])), h)
    return image[y0:y1, x0:x1], (float(x0), float(y0), float(x1), float(y1))


def run_jobs(model: VisionModel, jobs: list[Job], image: np.ndarray, frame_index: int, meta: dict
             ) -> list[JobResult]:
    out: list[JobResult] = []
    for job in jobs:
        pixels, box = _crop(image, job.box)
        if pixels.size == 0:
            continue
        t0 = time.perf_counter()
        dets = model.infer([Crop(pixels, box, frame_index, meta)])[0]
        ms = (time.perf_counter() - t0) * 1e3
        ox, oy = box[0], box[1]
        for d in dets:
            x0, y0, x1, y1 = d.bbox
            d.bbox = (x0 + ox, y0 + oy, x1 + ox, y1 + oy)
        out.append(JobResult(job, dets, ms, frame_index))
    return out


class SyncExecutor:
    mode = "sync"

    def __init__(self, model: VisionModel) -> None:
        self.model = model
        self.pending = 0

    def submit(self, jobs: list[Job], image: np.ndarray, frame_index: int, meta: dict) -> list[JobResult]:
        return run_jobs(self.model, jobs, image, frame_index, meta)

    def poll(self) -> list[JobResult]:
        return []

    def close(self) -> None:
        self.model.close()


class AsyncExecutor:
    mode = "async"

    def __init__(self, model: VisionModel) -> None:
        self.model = model
        self._lock = threading.Lock()
        self._work = threading.Condition(self._lock)
        self._inbox: tuple | None = None
        self._outbox: list[JobResult] = []
        self._busy = False
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="abksvd-ai", daemon=True)
        self._thread.start()

    @property
    def pending(self) -> int:
        with self._lock:
            return int(self._busy) + int(self._inbox is not None)

    def submit(self, jobs: list[Job], image: np.ndarray, frame_index: int, meta: dict) -> list[JobResult]:
        """Hand a plan to the worker if it is idle; returns results that are already done."""
        with self._work:
            if jobs and not self._busy and self._inbox is None:
                self._inbox = (jobs, image.copy(), frame_index, meta)
                self._work.notify()
        return self.poll()

    def poll(self) -> list[JobResult]:
        with self._lock:
            done, self._outbox = self._outbox, []
        return done

    def close(self) -> None:
        with self._work:
            self._stop = True
            self._work.notify()
        self._thread.join(timeout=2.0)
        self.model.close()

    def _loop(self) -> None:
        while True:
            with self._work:
                while self._inbox is None and not self._stop:
                    self._work.wait()
                if self._stop:
                    return
                jobs, image, frame_index, meta = self._inbox
                self._inbox = None
                self._busy = True
            try:
                results = run_jobs(self.model, jobs, image, frame_index, meta)
            except Exception as exc:  # a failing model must not kill the pipeline
                results = [JobResult(j, [], 0.0, frame_index, error=str(exc)) for j in jobs]
            with self._lock:
                self._outbox.extend(results)
                self._busy = False
