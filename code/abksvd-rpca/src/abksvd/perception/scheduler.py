"""Attention scheduling: deciding *when* and *where* a vision model runs.

Statistical detection is cheap and runs on every frame; a neural network is
expensive and, on an edge board, cannot. The two are complementary:

* motion evidence finds *where something changed*, at any size, at full
  rate — but cannot say what it is, and cannot see objects that stand still;
* a model says *what* something is and sees stationary objects — but costs
  tens of milliseconds per look.

So the scheduler treats model time as a budget and spends it where a look
is worth most:

=============  ===============================================================
verify         new tracks a model has never seen: is this a target or clutter?
               (a "no" lets the tracker reject swaying branches and glints)
refresh        confirmed tracks whose identity is stale or uncertain
keyframe       a periodic full-view sweep for what motion cannot see —
               parked or stopped objects; more frequent when the scene is hard
=============  ===============================================================

Each candidate gets a priority; jobs are chosen greedily by priority per
millisecond while budget remains. The budget is a *token bucket*: every
frame deposits a share of the frame period (set by the governor's level),
so a model slower than one frame still runs — every few frames — at the
granted average load, and short bursts are possible after quiet periods.
Costs are not guessed: they are learned online from measured latencies.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..types import BBox, TrackState, TrackView
from .model import ModelCard


@dataclass(slots=True)
class SchedulerConfig:
    reverify_s: float = 4.0        # refresh a confirmed track's identity this often
    keyframe_s: float = 3.0        # full-view sweep period at level 0; 0 disables
    roi_context: float = 0.75      # crop margin around a target, as a fraction of its size
    roi_min: int = 64              # minimum crop side, pixels
    max_rois: int = 4              # per frame
    budget_frac: float = 0.5       # share of the frame period available to models (sync mode)
    burst_frames: float = 4.0      # bucket capacity, in frames' worth of budget
    learn_costs: bool = True       # learn job costs from measured latency; False keeps the model card's
                                   # nominal cost, so the schedule does not depend on machine load

    def validate(self) -> None:
        if self.max_rois < 0 or self.roi_min < 8 or not 0.0 <= self.budget_frac <= 1.0:
            raise ValueError("ai.scheduler: need max_rois >= 0, roi_min >= 8, 0 <= budget_frac <= 1")


@dataclass(slots=True)
class Job:
    kind: str                       # "roi" | "keyframe"
    box: BBox                       # region of the frame, full-resolution pixels
    track_ids: tuple[int, ...]
    priority: float
    cost_ms: float
    reason: str


@dataclass(slots=True)
class Plan:
    jobs: list[Job] = field(default_factory=list)
    skipped: str | None = None      # why nothing was scheduled, if nothing was
    candidates: int = 0


class CostModel:
    """Exponentially averaged latency per job kind, seeded from the model card."""

    def __init__(self, card: ModelCard, alpha: float = 0.2) -> None:
        self.alpha = alpha
        self._ms = {"roi": card.nominal_ms, "keyframe": card.nominal_ms}

    def estimate(self, kind: str) -> float:
        return self._ms[kind]

    def observe(self, kind: str, ms: float) -> None:
        self._ms[kind] += self.alpha * (ms - self._ms[kind])


class AttentionScheduler:
    def __init__(self, config: SchedulerConfig, card: ModelCard) -> None:
        config.validate()
        self.config = config
        self.costs = CostModel(card)
        self._last_keyframe = float("-inf")
        self.tokens_ms = 0.0

    def plan(self, t: float, frame_size: tuple[int, int], tracks: list[TrackView],
             last_verified: Callable[[int], float], budget_ms: float | None, allow_roi: bool,
             keyframe_scale: float, difficulty: float = 0.0) -> Plan:
        cfg = self.config
        h, w = frame_size
        if budget_ms is not None:
            # The bucket must be able to bank at least one look: a model slower than
            # burst_frames frames would otherwise never be affordable and never run.
            cap = max(cfg.burst_frames * budget_ms, self.costs.estimate("roi"), self.costs.estimate("keyframe"))
            self.tokens_ms = min(self.tokens_ms + budget_ms, cap)
        cands: list[Job] = []
        if allow_roi:
            for tr in tracks:
                if tr.state is TrackState.REJECTED:
                    continue
                since = t - last_verified(tr.id)
                if tr.verified is None:
                    if tr.state is TrackState.TENTATIVE and tr.hits < 2:
                        continue                         # let a blob prove it persists first
                    prio, why = (1.5 if tr.state is TrackState.TENTATIVE else 1.2), "verify"
                elif tr.state is not TrackState.TENTATIVE and since > cfg.reverify_s:
                    prio = 0.3 + 0.2 * min(since / cfg.reverify_s, 3.0) + 0.3 * (1.0 - tr.label_score)
                    why = "refresh"
                else:
                    continue
                cands.append(Job("roi", self._roi(tr.bbox, w, h), (tr.id,), prio, self.costs.estimate("roi"), why))
        period = cfg.keyframe_s * keyframe_scale / (1.0 + difficulty)
        if keyframe_scale > 0 and period > 0 and t - self._last_keyframe >= period:
            overdue = (t - self._last_keyframe) / period if self._last_keyframe > float("-inf") else 2.0
            cands.append(Job("keyframe", (0.0, 0.0, float(w), float(h)), (), 1.0 + min(overdue, 2.0),
                             self.costs.estimate("keyframe"), "sweep"))
        if not cands:
            return Plan(skipped="nothing to look at" if allow_roi or keyframe_scale > 0 else "disabled at this level")

        cands = _merge_overlapping(cands)
        cands.sort(key=lambda j: j.priority / max(j.cost_ms, 1e-3), reverse=True)
        chosen: list[Job] = []
        spent, rois = 0.0, 0
        for job in cands:
            if job.kind == "roi" and rois >= cfg.max_rois:
                continue
            if budget_ms is not None and spent + job.cost_ms > self.tokens_ms:
                continue
            chosen.append(job)
            spent += job.cost_ms
            rois += job.kind == "roi"
        if budget_ms is not None:
            self.tokens_ms -= spent
        if any(j.kind == "keyframe" for j in chosen):
            self._last_keyframe = t
        return Plan(chosen, None if chosen else "saving budget", len(cands))

    def _roi(self, box: BBox, w: int, h: int) -> BBox:
        x0, y0, x1, y1 = box
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max((x1 - x0), (y1 - y0)) * (1.0 + 2.0 * self.config.roi_context)
        side = min(max(side, float(self.config.roi_min)), float(min(w, h)))
        nx0 = min(max(cx - side / 2, 0.0), w - side)
        ny0 = min(max(cy - side / 2, 0.0), h - side)
        return (nx0, ny0, nx0 + side, ny0 + side)


def _merge_overlapping(jobs: list[Job]) -> list[Job]:
    """One crop for neighbours: overlapping ROI jobs become one job covering all their tracks."""
    rois = [j for j in jobs if j.kind == "roi"]
    rest = [j for j in jobs if j.kind != "roi"]
    merged: list[Job] = []
    for j in sorted(rois, key=lambda j: -j.priority):
        for m in merged:
            if _overlap(m.box, j.box) > 0.5 * min(_area(m.box), _area(j.box)):
                m.box = (min(m.box[0], j.box[0]), min(m.box[1], j.box[1]),
                         max(m.box[2], j.box[2]), max(m.box[3], j.box[3]))
                m.track_ids = m.track_ids + j.track_ids
                m.priority += 0.5 * j.priority
                break
        else:
            merged.append(Job(j.kind, j.box, j.track_ids, j.priority, j.cost_ms, j.reason))
    return merged + rest


def _area(b: BBox) -> float:
    return max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)


def _overlap(a: BBox, b: BBox) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
