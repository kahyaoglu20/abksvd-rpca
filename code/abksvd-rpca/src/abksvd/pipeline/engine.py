"""The per-frame pipeline: one frame in, one :class:`~abksvd.types.FrameResult` out.

::

    frame ─▶ modality ─▶ background ─▶ detector ─▶ screen ─┐
                         (separate)    (z-map,      (ghosts, │
                            ▲           blobs)      scene    ▼
                            │                       change)  fuse ─▶ tracker ─▶ result
                            │                                 ▲         │
                            │       scheduler ─▶ executor ────┘         │
                            │       (budget)     (vision model)         │
                            └──── protect confirmed tracks ◀────────────┘
                                         governor ◀── frame time, temperature

The engine owns the stages and the feedback between them, and nothing else:
no threads, no I/O, no clocks other than for measuring itself. That keeps it
deterministic for tests and benchmarks; :mod:`abksvd.pipeline.runner` adds
the real-time loop around it.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import numpy as np

from ..config import Config, ConfigError
from ..detect import DetectorConfig, MotionDetector
from ..perception import AsyncExecutor, AttentionScheduler, SyncExecutor, VisionModel, fuse
from ..platform import DeviceProfile, Governor, SimulatedThermal, SysfsTelemetry, load_profile
from ..registry import MODALITIES, MODELS, SOURCES
from ..sensors import Modality, Source, stretch_to_uint8
from ..track import Tracker, iou_matrix
from ..types import AIStats, BBox, Detection, Event, Frame, FrameResult, SceneStats, TrackState, TrackView
from .background import BackgroundModel

#: Settings an operator may change while the pipeline runs: (section, key) → (type, min, max, label).
LIVE_CONTROLS: dict[str, tuple[type, float, float, str]] = {
    "detect.pfa": (float, 1e-8, 1e-2, "False-alarm rate per pixel"),
    "detect.min_area": (int, 1, 64, "Minimum blob area (grid px)"),
    "background.forgetting": (float, 0.8, 0.999, "Background memory"),
    "background.kappa": (float, 1.5, 5.0, "Cleaning threshold (σ)"),
    "track.n_init": (int, 1, 10, "Hits to confirm a track"),
    "track.max_coast_s": (float, 0.1, 10.0, "Coast time (s)"),
    "ai.scheduler.keyframe_s": (float, 0.0, 30.0, "Model sweep period (s)"),
    "ai.scheduler.max_rois": (int, 0, 16, "Model looks per frame"),
}


class Pipeline:
    def __init__(self, config: Config, modality: Modality, model: VisionModel | None = None,
                 profile: DeviceProfile | None = None, source_fps: float = 0.0) -> None:
        self.config = config
        self.modality = modality
        self.profile = profile or load_profile(config.device.profile)
        prof = self.profile

        bg_cfg = config.background
        if bg_cfg.max_pixels is None:
            bg_cfg = replace(bg_cfg, max_pixels=prof.max_pixels)
        self.background = BackgroundModel(bg_cfg, noise_floor=modality.noise_floor)
        self._detect_overrides = dict(config.detect)
        self.detector = self._make_detector()
        self.tracker = Tracker(config.track)

        gov = config.governor
        if gov.throttle_c is None:
            gov = replace(gov, throttle_c=prof.throttle_c, resume_c=prof.resume_c if gov.resume_c is None else gov.resume_c)
        self.governor = Governor(gov, prof.levels)
        self.governor.set_period(source_fps)
        self.thermal = SimulatedThermal() if config.device.simulate_thermal else None
        self.sysfs = None if self.thermal else SysfsTelemetry(prof.thermal_zones, prof.power_rails, prof.power_scale)
        self._telemetry: dict[str, float | None] = {"temp_c": None, "power_w": None, "load": None}

        self.model = model
        self.ai_enabled = bool(config.ai.enabled and model is not None)
        self.scheduler = AttentionScheduler(config.ai.scheduler, model.card) if model else None
        self.executor = None
        if model is not None:
            model.load()
            self.executor = AsyncExecutor(model) if config.ai.mode == "async" else SyncExecutor(model)

        self.capture_layers = False
        # Experiments only: replaces the tracker-derived protection boxes (e.g. ground-truth
        # boxes as an upper bound on what any tracker could deliver). Never set in deployment.
        self.protect_override = None
        self.frames = 0
        self.skipped = 0
        self._ff: float | None = None
        self._last_t: float | None = None

    # ------------------------------------------------------------------ build

    @classmethod
    def from_config(cls, config: Config) -> tuple[Pipeline, Source]:
        """Instantiate source, modality, model and pipeline from a configuration."""
        import abksvd.perception  # noqa: F401  (register built-ins)
        import abksvd.sensors  # noqa: F401

        profile = load_profile(config.device.profile)
        source = SOURCES.create(config.source.kind, **config.source.params)
        modality = MODALITIES.create(config.modality or source.info.modality, **config.modality_params)
        model = None
        if config.ai.model is not None:
            params = dict(config.ai.model.params)
            if config.ai.model.kind == "onnx":       # board knowledge the model file cannot have
                params.setdefault("providers", profile.onnx_providers)
                params.setdefault("threads", profile.threads)
            model = MODELS.create(config.ai.model.kind, **params)
        return cls(config, modality, model, profile, source_fps=source.info.fps), source

    def close(self) -> None:
        if self.executor is not None:
            self.executor.close()

    def _make_detector(self) -> MotionDetector:
        merged = {**self.modality.detect_defaults, **self._detect_overrides}
        return MotionDetector(DetectorConfig(**merged))

    # ------------------------------------------------------------- per frame

    def process(self, frame: Frame) -> FrameResult | None:
        spec = self.governor.spec
        if spec.frame_stride > 1 and frame.index % spec.frame_stride:
            self.skipped += 1
            return None
        start = time.perf_counter()
        timings: dict[str, float] = {}
        events: list[Event] = []

        @contextmanager
        def stage(name: str):
            t0 = time.perf_counter()
            yield
            timings[name] = (time.perf_counter() - t0) * 1e3

        with stage("condition"):
            signal = self.modality.signal(frame)

        views = self.tracker.views()
        # Protect only tracks that earned it — seen to travel, or confirmed by a model — and,
        # unless a model vouches for them, not forever: a static blob nobody verified may be
        # a model error, and protecting it indefinitely would make the error permanent.
        still_limit = self.background.config.protect_still_s
        need_motion = self.background.config.protect_requires_motion
        protect = [tr.bbox for tr in views
                   if tr.state in (TrackState.CONFIRMED, TrackState.COASTING)
                   and (tr.verified or ((tr.moved or not need_motion) and tr.verified is None
                                        and tr.still_s < still_limit))]
        if self.protect_override is not None:
            protect = self.protect_override(frame)
        movers = [tr.bbox for tr in views if _moving(tr)]
        with stage("separate"):
            self.background.set_grid_scale(spec.grid_scale)
            st = self.background.step(signal, protect, learn=frame.index % spec.learn_every == 0,
                                      foreground_fraction=self._ff, movers=movers)
        events += [Event(frame.index, k, m, "warning" if k == "scene_change" else "info") for k, m in st.events]

        with stage("detect"):
            f = st.factor
            res = self.detector.detect(st.residual, st.scale, (f, f))
            motion = res.detections
            if st.shift != (0.0, 0.0):                  # back from stabilised to sensor coordinates
                dx, dy = st.shift[1] * f, st.shift[0] * f
                for d in motion:
                    x0, y0, x1, y1 = d.bbox
                    d.bbox = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
            if st.phase == "bootstrap":
                motion = []          # the provisional median is for display, not for spawning tracks
            else:
                motion, _ = self.background.screen(motion)   # model errors are healed inside
                self._ff = res.foreground_fraction

        scene = self._scene(st, res.foreground_fraction)
        with stage("ai"):
            ai_dets, ai_stats, rois, ai_events = self._run_models(frame, views, spec, scene.difficulty)
        events += ai_events

        with stage("track"):
            fused = fuse(motion, ai_dets, self.config.ai.fusion_iou, self.config.ai.min_score)
            h, w = signal.shape[:2]
            tracks = self.tracker.update(fused, frame.timestamp, bounds=(w, h))
        events += [Event(frame.index, k, f"#{tid} {m}") for k, tid, m in self.tracker.events]
        self.tracker.events.clear()

        busy = time.perf_counter() - start
        msg = self._govern(busy, frame.timestamp)
        if msg:
            events.append(Event(frame.index, "level", msg, "warning" if "down" in msg else "info"))
        self.frames += 1

        result = FrameResult(frame.index, frame.timestamp, fused, tracks, scene, ai_stats, self.governor.level,
                             timings, events, rois)
        if self.capture_layers:
            result.display = self.modality.display(frame)
            result.layers = {
                "background": stretch_to_uint8(st.background),
                "evidence": np.clip(res.evidence * (255.0 / (2.0 * res.kappa)), 0, 255).astype(np.uint8),
                "foreground": (res.mask * 255).astype(np.uint8),
            }
        return result

    # -------------------------------------------------------------- helpers

    def _scene(self, st, fg_fraction: float) -> SceneStats:
        sub = self.background.subspace
        sep = sub.separability if sub is not None else float("nan")
        dyn = self.background.dynamic_fraction
        # Independent sources of difficulty, combined like probabilities of trouble.
        parts = [0.0 if math.isnan(sep) else sep, min(1.0, fg_fraction / 0.05), min(1.0, dyn / 0.15)]
        difficulty = 1.0 - math.prod(1.0 - p for p in parts)
        return SceneStats(rank=sub.rank if sub is not None else 0, separability=sep,
                          noise_sigma=float(st.sigma), foreground_fraction=float(fg_fraction),
                          difficulty=float(difficulty), phase=st.phase, grid=st.grid)

    def _run_models(self, frame: Frame, views: list[TrackView], spec, difficulty: float):
        if self.model is None or self.scheduler is None:
            return [], AIStats(skipped="no model configured"), [], []
        events: list[Event] = []
        results = self.executor.poll()
        plan_jobs = []
        skipped = None
        image = self.modality.ai_image(frame) if self.ai_enabled else None
        if not self.ai_enabled:
            skipped = "disabled by operator"
        elif image is None:
            skipped = f"modality '{self.modality.name}' has no image for models"
        else:
            period = self.governor.period
            budget = None if period is None else spec.ai_budget_frac * period * 1e3
            plan = self.scheduler.plan(frame.timestamp, image.shape[:2], views, self.tracker.last_verified,
                                       budget, spec.ai_roi, spec.ai_keyframe_scale, difficulty)
            plan_jobs, skipped = plan.jobs, plan.skipped
            if plan_jobs:
                try:
                    results += self.executor.submit(plan_jobs, image, frame.index, frame.meta)
                except Exception as exc:          # a broken model must not stop the sensor loop
                    events.append(Event(frame.index, "ai_error", f"{self.model.card.name}: {exc}", "error"))
        detections: list[Detection] = []
        spent = 0.0
        sync = self.executor.mode == "sync"
        current = {tr.id: tr for tr in views}
        for r in results:
            if r.error:
                events.append(Event(frame.index, "ai_error", r.error, "error"))
                continue
            if self.scheduler.config.learn_costs:
                self.scheduler.costs.observe(r.job.kind, r.ms)
            spent += r.ms if r.frame_index == frame.index else 0.0
            for tid in r.job.track_ids:
                tr = current.get(tid)
                if tr is not None:
                    hit = _best_match(tr.bbox, r.detections)
                    self.tracker.verify(tid, hit is not None, hit.label if hit else None,
                                        hit.score if hit else 0.0, hit.bbox if (hit and sync) else None)
            if sync or r.job.kind == "keyframe":
                detections.extend(r.detections)
        stats = AIStats(jobs=len(plan_jobs), rois=sum(j.kind == "roi" for j in plan_jobs),
                        keyframe=any(j.kind == "keyframe" for j in plan_jobs), spent_ms=spent,
                        budget_ms=(spec.ai_budget_frac * self.governor.period * 1e3) if self.governor.period else 0.0,
                        skipped=skipped, pending=self.executor.pending)
        return detections, stats, [j.box for j in plan_jobs], events

    def _govern(self, busy: float, t: float) -> str | None:
        temp = None
        if self.thermal is not None:
            dt = 0.0 if self._last_t is None else max(t - self._last_t, 0.0)
            self.thermal.step(self.governor.utilization, dt)
            sample = self.thermal.read()
            self._telemetry = {"temp_c": sample.temp_c, "power_w": sample.power_w, "load": None}
            temp = sample.temp_c
        elif self.sysfs is not None and self.frames % max(1, self.config.device.telemetry_every) == 0:
            sample = self.sysfs.read()
            self._telemetry = {"temp_c": sample.temp_c, "power_w": sample.power_w, "load": sample.load}
        temp = self._telemetry["temp_c"] if temp is None else temp
        self._last_t = t
        return self.governor.observe(busy, t, temp)

    @property
    def telemetry(self) -> dict[str, float | None]:
        return dict(self._telemetry, utilization=self.governor.utilization)

    # --------------------------------------------------------------- control

    def controls(self) -> list[dict[str, Any]]:
        """Live-tunable settings with their current values, for operator interfaces."""
        out = []
        for key, (typ, lo, hi, label) in LIVE_CONTROLS.items():
            if key.startswith("ai.") and self.model is None:
                continue
            out.append({"key": key, "label": label, "type": typ.__name__, "min": lo, "max": hi,
                        "value": self._get(key), "log": key == "detect.pfa"})
        return out

    def apply(self, command: dict[str, Any]) -> str:
        """Execute an operator command; returns a human-readable acknowledgement."""
        op = command.get("op")
        if op == "reset_background":
            self.background.reset()
            return "background model reset; re-learning"
        if op == "reset_tracks":
            self.tracker.reset()
            return "tracks cleared"
        if op == "pin_level":
            level = command.get("level")
            self.governor.pin(None if level is None else int(level))
            return "governor automatic" if level is None else f"service level pinned to L{self.governor.level}"
        if op == "ai":
            if self.model is None:
                raise ConfigError("no vision model is configured")
            self.ai_enabled = bool(command.get("enabled"))
            return f"vision model {'enabled' if self.ai_enabled else 'disabled'}"
        if op == "set":
            return self._set(str(command.get("key")), command.get("value"))
        raise ConfigError(f"unknown command {op!r}")

    def _get(self, key: str) -> Any:
        section, _, name = key.rpartition(".")
        if section == "detect":
            return getattr(self.detector.config, name)
        return getattr(self._section(section), name)

    def _section(self, section: str):
        return {"background": self.background.config, "track": self.tracker.config,
                "ai.scheduler": self.scheduler.config if self.scheduler else None}[section]

    def _set(self, key: str, value: Any) -> str:
        if key not in LIVE_CONTROLS:
            raise ConfigError(f"{key!r} cannot be changed while running")
        typ, lo, hi, label = LIVE_CONTROLS[key]
        v = typ(value)
        if not lo <= v <= hi:
            raise ConfigError(f"{key} must lie in [{lo}, {hi}]")
        section, _, name = key.rpartition(".")
        if section == "detect":
            self._detect_overrides[name] = v
            self.detector = self._make_detector()
        else:
            target = self._section(section)
            setattr(target, name, v)
            target.validate()
            if section == "background" and name == "forgetting" and self.background.subspace is not None:
                self.background.subspace.forgetting = v
            if section == "background" and name == "kappa" and self.background.subspace is not None:
                self.background.subspace.kappa = v
        return f"{label} set to {v:g}" if isinstance(v, float) else f"{label} set to {v}"


def _moving(tr: TrackView) -> bool:
    """Has travelled since birth and is still under way: not clutter jittering in place."""
    w, h = tr.bbox[2] - tr.bbox[0], tr.bbox[3] - tr.bbox[1]
    return tr.moved and math.hypot(*tr.velocity) > 0.5 * max(w, h, 1.0)


def _best_match(box: BBox, detections: list[Detection]) -> Detection | None:
    if not detections:
        return None
    iou = iou_matrix(np.array([box]), np.array([d.bbox for d in detections]))[0]
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    inside = np.array([d.bbox[0] <= cx <= d.bbox[2] and d.bbox[1] <= cy <= d.bbox[3] for d in detections])
    score = np.where((iou >= 0.1) | inside, iou + 0.5 * inside + np.array([d.score for d in detections]), -1.0)
    j = int(np.argmax(score))
    return detections[j] if score[j] >= 0 else None
