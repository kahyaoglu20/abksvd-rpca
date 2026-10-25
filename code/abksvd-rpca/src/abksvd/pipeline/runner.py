"""The real-time loop around a :class:`~abksvd.pipeline.engine.Pipeline`.

The runner owns the thread, the clock and the outside world: it reads the
source, paces recorded sources at their native rate (dropping frames when
processing falls behind, exactly as a live camera would), applies operator
commands *between* frames (so the pipeline never needs locks), records
results, and publishes the latest result for observers such as the GUI.
"""
from __future__ import annotations

import json
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from ..registry import SOURCES
from ..sensors import Source
from ..types import Event, FrameResult
from .engine import Pipeline


@dataclass(slots=True)
class RunStats:
    frames_in: int = 0
    processed: int = 0
    dropped: int = 0              # behind real time
    skipped: int = 0              # governor frame stride
    fps: float = 0.0              # processed frames per second (wall clock)
    started: float = field(default_factory=time.monotonic)
    running: bool = False
    paused: bool = False
    finished: bool = False
    error: str | None = None


class Runner:
    def __init__(self, pipeline: Pipeline, source: Source, realtime: bool = True,
                 max_frames: int | None = None, record: str | None = None) -> None:
        self.pipeline = pipeline
        self.source = source
        self.realtime = bool(realtime) and not source.info.live
        self.max_frames = max_frames
        self.stats = RunStats()
        self.events: deque[Event] = deque(maxlen=200)
        self._commands: queue.Queue[tuple[dict[str, Any], Callable[[str, bool], None] | None]] = queue.Queue()
        self._latest: FrameResult | None = None
        self._lock = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._version = 0
        self._stop = threading.Event()
        self._step = threading.Event()
        self._thread: threading.Thread | None = None
        self._record = open(record, "w", encoding="utf-8") if record else None
        self._times: deque[float] = deque(maxlen=60)

    # ------------------------------------------------------------- lifecycle

    def start(self) -> Runner:
        self._thread = threading.Thread(target=self._loop, name="abksvd-runner", daemon=True)
        self._thread.start()
        return self

    def run(self) -> RunStats:
        """Run in the calling thread until the source ends, ``max_frames`` or ``stop()``."""
        self._loop()
        return self.stats

    def stop(self) -> None:
        self._stop.set()
        self._step.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)

    def command(self, cmd: dict[str, Any], reply: Callable[[str, bool], None] | None = None) -> None:
        """Queue an operator command; ``reply(message, ok)`` is called from the runner thread."""
        self._commands.put((cmd, reply))
        self._step.set()

    # ------------------------------------------------------------ observers

    def latest(self) -> tuple[int, FrameResult | None]:
        with self._lock:
            return self._version, self._latest

    def wait(self, version: int, timeout: float = 1.0) -> int:
        """Block until a result newer than ``version`` is published (or timeout)."""
        with self._changed:
            self._changed.wait_for(lambda: self._version != version or self._stop.is_set(), timeout)
            return self._version

    # ------------------------------------------------------------------ loop

    def _loop(self) -> None:
        self.stats.running = True
        wall0, media0 = time.monotonic(), None
        try:
            while not self._stop.is_set():
                self._drain_commands()
                if self.stats.paused and not self._step.is_set():
                    self._step.wait(0.1)
                    continue
                stepping = self.stats.paused
                self._step.clear()
                if self.max_frames is not None and self.stats.frames_in >= self.max_frames:
                    break
                frame = self.source.read()
                if frame is None:
                    break
                self.stats.frames_in += 1
                if self.realtime:
                    media0 = frame.timestamp if media0 is None else media0
                    lag = (time.monotonic() - wall0) - (frame.timestamp - media0)
                    if lag < 0:
                        time.sleep(-lag)
                    elif lag > 1.5 / max(self.source.info.fps, 1e-6) and not stepping:
                        self.stats.dropped += 1         # a live sensor would have overwritten it
                        continue
                result = self.pipeline.process(frame)
                if result is None:
                    self.stats.skipped += 1
                    continue
                self._publish(result)
        except Exception as exc:  # surface, don't swallow: the GUI shows it and the CLI exits non-zero
            self.stats.error = f"{type(exc).__name__}: {exc}"
            self.events.append(Event(self.stats.frames_in, "error", self.stats.error, "error"))
            raise
        finally:
            self.stats.running = False
            self.stats.finished = True
            if self._record:
                self._record.close()
                self._record = None
            with self._changed:
                self._version += 1
                self._changed.notify_all()

    def _publish(self, result: FrameResult) -> None:
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) > 1:
            self.stats.fps = (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-9)
        self.stats.processed += 1
        self.events.extend(result.events)
        if self._record:
            self._record.write(json.dumps(result_to_json(result)) + "\n")
        with self._changed:
            self._latest = result
            self._version += 1
            self._changed.notify_all()

    def _drain_commands(self) -> None:
        while True:
            try:
                cmd, reply = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                msg = self._execute(cmd)
                ok = True
            except Exception as exc:
                msg, ok = str(exc), False
            self.events.append(Event(self.stats.frames_in, "command", msg, "info" if ok else "error"))
            if reply:
                reply(msg, ok)

    def _execute(self, cmd: dict[str, Any]) -> str:
        op = cmd.get("op")
        if op == "pause":
            self.stats.paused = True
            return "paused"
        if op == "resume":
            self.stats.paused = False
            return "resumed"
        if op == "step":
            self.stats.paused = True
            self._step.set()
            return "stepped one frame"
        if op == "source":
            spec = cmd.get("params", {})
            new = SOURCES.create(cmd["kind"], **spec)
            self.source.close()
            self.source = new
            self.pipeline.background.reset()
            self.pipeline.tracker.reset()
            self.pipeline.governor.set_period(new.info.fps)
            return f"source switched to {new.info.name}"
        return self.pipeline.apply(cmd)


def result_to_json(r: FrameResult) -> dict[str, Any]:
    """Compact, stable JSON form of a result (no image layers)."""
    def box(b):
        return [round(float(v), 1) for v in b]

    return {
        "frame": r.index, "t": round(r.timestamp, 4), "level": r.level,
        "timings_ms": {k: round(v, 3) for k, v in r.timings_ms.items()},
        "scene": {"rank": r.scene.rank, "separability": _num(r.scene.separability),
                  "noise": _num(r.scene.noise_sigma), "foreground": round(r.scene.foreground_fraction, 5),
                  "difficulty": round(r.scene.difficulty, 3), "phase": r.scene.phase, "grid": list(r.scene.grid)},
        "ai": {"jobs": r.ai.jobs, "rois": r.ai.rois, "keyframe": r.ai.keyframe, "spent_ms": round(r.ai.spent_ms, 2),
               "budget_ms": round(r.ai.budget_ms, 2), "skipped": r.ai.skipped, "pending": r.ai.pending},
        "tracks": [{"id": t.id, "state": t.state.value, "bbox": box(t.bbox),
                    "velocity": [round(v, 1) for v in t.velocity], "score": round(t.score, 3), "label": t.label,
                    "label_score": round(t.label_score, 3), "age_s": round(t.age_s, 2), "verified": t.verified}
                   for t in r.tracks],
        "detections": [{"bbox": box(d.bbox), "score": round(d.score, 3), "source": d.source.value,
                        "label": d.label, "snr": round(d.snr, 2)} for d in r.detections],
        "rois": [box(b) for b in r.rois],
        "events": [{"kind": e.kind, "message": e.message, "severity": e.severity} for e in r.events],
    }


def _num(x: float) -> float | None:
    """JSON has no NaN or infinity; "unknown" is null."""
    return round(float(x), 6) if math.isfinite(x) else None
