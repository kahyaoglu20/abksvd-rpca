"""Multi-target tracker: two-stage (ByteTrack-style) association, Kalman motion,
explicit lifecycle, and hooks for vision-model verification.

Lifecycle::

    TENTATIVE ──n_init hits──▶ CONFIRMED ◀──hit── COASTING
        │                          │ miss            │ coast > max_coast_s
        └── miss ──▶ removed       └────────▶ COASTING ──▶ removed

    any live track ── vision model finds nothing there, repeatedly ──▶ REJECTED

Rejected tracks keep absorbing their detections (so clutter does not respawn
as fresh tentative tracks every frame) but are never reported.

Association cost is the negative log-likelihood of the detection under
the track's predicted centre, ``d² + ln|S|``, gated at a χ² quantile, with
an IoU bonus. Plain Mahalanobis distance is not enough: a long-coasting
track has a huge covariance, which makes *every* detection look close, and
it would steal detections from well-localised tracks. The ``ln|S|`` term
charges uncertainty its price. IoU matters because small, fast targets often
have zero overlap with their prediction while neighbours of different size
need telling apart.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import BBox, Detection, DetectionSource, TrackState, TrackView
from .assignment import assign, iou_matrix
from .kalman import CVKalman, mahalanobis_sq


@dataclass(slots=True)
class TrackerConfig:
    high_score: float = 0.5        # detections that may start tracks and match in stage 1
    low_score: float = 0.1         # weaker detections may only extend confirmed tracks
    n_init: int = 3                # hits to confirm
    max_coast_s: float = 1.0       # how long a confirmed track survives without detections
    gate_chi2: float = 13.8        # 99.9 % gate for 2 degrees of freedom
    gate_sizes: float = 3.0        # physical gate: centre may move at most this many body sizes …
    gate_min_px: float = 24.0      # … but always at least this far
    accel_std: float = 150.0       # px/s², process noise
    velocity_std: float = 200.0    # px/s, prior on a new track's velocity
    min_meas_std: float = 1.0      # px, floor on detection centre uncertainty
    size_alpha: float = 0.3        # EMA rate for box size from motion detections
    reject_after: int = 2          # vision-model misses (without any hit) before rejecting
    label_decay: float = 0.9
    still_radius: float = 1.0      # body sizes the centre must leave its anchor by to count as travelling
    revoke_after: int = 0          # consecutive vision-model misses that revoke a verification; 0: never

    def validate(self) -> None:
        if not 0.0 <= self.low_score <= self.high_score <= 1.0:
            raise ValueError("need 0 <= track.low_score <= track.high_score <= 1")
        if self.n_init < 1 or self.max_coast_s <= 0 or self.gate_chi2 <= 0:
            raise ValueError("track.n_init, track.max_coast_s and track.gate_chi2 must be positive")
        if self.still_radius <= 0:
            raise ValueError("track.still_radius must be positive")
        if self.revoke_after < 0:
            raise ValueError("track.revoke_after must be >= 0")


class _Track:
    __slots__ = ("id", "kf", "w", "h", "state", "hits", "misses", "born", "last_seen", "score",
                 "labels", "ai_hits", "ai_misses", "ai_miss_run", "last_verified", "origin", "moved",
                 "still_since", "anchor")

    def __init__(self, tid: int, det: Detection, t: float, cfg: TrackerConfig, R: np.ndarray) -> None:
        self.id = tid
        self.kf = CVKalman(det.center, R, cfg.accel_std, cfg.velocity_std)
        self.w, self.h = det.size
        self.state = TrackState.TENTATIVE
        self.hits, self.misses = 1, 0
        self.born = self.last_seen = t
        self.score = det.score
        self.labels: dict[str, float] = {}
        self.ai_hits = self.ai_misses = 0
        self.ai_miss_run = 0           # vision-model misses since the last hit
        self.last_verified = -np.inf
        self.origin = det.center
        self.moved = False             # travelled more than twice its own size since birth
        self.still_since = t           # when the centre last left its anchor
        self.anchor = det.center
        if det.label:
            self.labels[det.label] = det.label_score or det.score

    @property
    def bbox(self) -> BBox:
        cx, cy = self.kf.center
        return (cx - self.w / 2, cy - self.h / 2, cx + self.w / 2, cy + self.h / 2)

    @property
    def label(self) -> tuple[str | None, float]:
        if not self.labels:
            return None, 0.0
        name = max(self.labels, key=self.labels.get)
        return name, self.labels[name] / max(sum(self.labels.values()), 1e-9)

    def view(self, t: float, revoke_after: int = 0) -> TrackView:
        name, conf = self.label
        verified = None if self.ai_hits + self.ai_misses == 0 else self.ai_hits > 0
        if verified and revoke_after and self.ai_miss_run >= revoke_after:
            # Re-verifying policy: a verification lapses after ``revoke_after`` consecutive empty
            # looks, so a region the model confirmed once cannot stay protected for the life of
            # the track on the strength of that one look. 0 keeps the verify-once rule.
            verified = False
        return TrackView(self.id, self.state, self.bbox, self.kf.velocity, float(self.score), name,
                         float(conf), float(t - self.born), self.hits, self.misses, verified, self.moved,
                         float(t - self.still_since) if self.still_since is not None else 0.0)


class Tracker:
    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.config.validate()
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._t: float | None = None
        self._bounds: tuple[float, float] | None = None
        self.events: list[tuple[str, int, str]] = []   # (kind, track id, message), drained by caller

    # ----------------------------------------------------------------- public

    def update(self, detections: list[Detection], t: float, bounds: tuple[float, float] | None = None
               ) -> list[TrackView]:
        """Advance to time ``t`` with this frame's detections; ``bounds`` = (width, height) of the view."""
        cfg = self.config
        self._bounds = bounds
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        for tr in self._tracks:
            tr.kf.predict(dt)

        high = [d for d in detections if d.score >= cfg.high_score]
        low = [d for d in detections if cfg.low_score <= d.score < cfg.high_score]

        # Stage 1: every live track against confident detections.
        pairs, free_tracks, free_high = self._associate(self._tracks, high)
        for ti, di in pairs:
            self._hit(self._tracks[ti], high[di], t)

        # Stage 2: established tracks may be extended by weak detections.
        established = [self._tracks[i] for i in free_tracks
                       if self._tracks[i].state in (TrackState.CONFIRMED, TrackState.COASTING,
                                                    TrackState.REJECTED)]
        pairs2, _, _ = self._associate(established, low)
        rescued = set()
        for ti, di in pairs2:
            self._hit(established[ti], low[di], t)
            rescued.add(established[ti].id)

        for i in free_tracks:
            tr = self._tracks[i]
            if tr.id not in rescued:
                self._miss(tr, t)

        for di in free_high:
            self._spawn(high[di], t)

        self._tracks = [tr for tr in self._tracks if not self._expired(tr, t)]
        return self.views()

    def views(self, include_rejected: bool = False) -> list[TrackView]:
        t = self._t or 0.0
        return [tr.view(t, self.config.revoke_after) for tr in self._tracks
                if include_rejected or tr.state is not TrackState.REJECTED]

    def verify(self, track_id: int, found: bool, label: str | None = None, score: float = 0.0,
               bbox: BBox | None = None) -> None:
        """Record a vision model's verdict on a track (ROI verification)."""
        tr = self._find(track_id)
        if tr is None:
            return
        tr.last_verified = self._t or 0.0
        if found:
            tr.ai_hits += 1
            tr.ai_miss_run = 0
            if label:
                self._vote(tr, label, score)
            if bbox is not None:                      # models give better extents than blobs
                tr.w, tr.h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if tr.state is TrackState.REJECTED:
                tr.state = TrackState.CONFIRMED
        else:
            tr.ai_misses += 1
            tr.ai_miss_run += 1
            if tr.ai_hits == 0 and tr.ai_misses >= self.config.reject_after \
                    and tr.state is not TrackState.REJECTED:
                tr.state = TrackState.REJECTED
                self.events.append(("track_rejected", tr.id, "vision model found nothing; treated as clutter"))

    def last_verified(self, track_id: int) -> float:
        tr = self._find(track_id)
        return -np.inf if tr is None else tr.last_verified

    def reset(self) -> None:
        self._tracks.clear()
        self._t = None

    # -------------------------------------------------------------- internals

    def _associate(self, tracks: list[_Track], dets: list[Detection]):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        centers = np.array([d.center for d in dets])
        covs = np.array([self._meas_cov(d) for d in dets])
        d2, logdet = mahalanobis_sq([tr.kf for tr in tracks], centers, covs)
        iou = iou_matrix(np.array([tr.bbox for tr in tracks]), np.array([d.bbox for d in dets]))
        # Statistical gate *and* a physical one: a long-coasting track's covariance is so
        # large that the χ² gate alone would let it jump across the image.
        pred = np.array([tr.kf.center for tr in tracks])
        reach = np.array([max(self.config.gate_sizes * max(tr.w, tr.h), self.config.gate_min_px) for tr in tracks])
        dist = np.hypot(centers[None, :, 0] - pred[:, None, 0], centers[None, :, 1] - pred[:, None, 1])
        valid = ((d2 <= self.config.gate_chi2) & (dist <= reach[:, None])) | (iou > 0.3)
        cost = np.where(valid, d2 + logdet - 4.0 * iou, np.inf)
        return assign(cost, max_cost=1e12)

    def _meas_cov(self, det: Detection) -> np.ndarray:
        floor = self.config.min_meas_std ** 2
        if det.cov is not None:
            return det.cov + floor * np.eye(2)
        w, h = det.size                       # model boxes: centre known to a fraction of the size
        return np.diag([max((0.1 * w) ** 2, floor), max((0.1 * h) ** 2, floor)])

    def _hit(self, tr: _Track, det: Detection, t: float) -> None:
        tr.kf.update(det.center, self._meas_cov(det))
        cx, cy = tr.kf.center
        size = max(tr.w, tr.h, 2.0)
        if not tr.moved:
            # Two body lengths: a ghost or a flickering blob can shift its centre by
            # up to its own size as its shape changes, but cannot travel.
            tr.moved = np.hypot(cx - tr.origin[0], cy - tr.origin[1]) > 2.0 * size
        # Stillness is measured by displacement from an anchor, not by speed. The centre of
        # a ghost or a flickering blob jitters — its speed estimate spikes — without going
        # anywhere; a speed test restarts the clock on every spike, so protection of such a
        # model error never expires (observed on CDnet parking and tramstop). The expiry
        # clock must be one the error itself cannot reset.
        if np.hypot(cx - tr.anchor[0], cy - tr.anchor[1]) > self.config.still_radius * size:
            tr.anchor, tr.still_since = (cx, cy), t
        alpha = 0.7 if det.source is not DetectionSource.MOTION else self.config.size_alpha
        w, h = det.size
        tr.w += alpha * (w - tr.w)
        tr.h += alpha * (h - tr.h)
        tr.hits += 1
        tr.misses = 0
        tr.last_seen = t
        tr.score += 0.3 * (det.score - tr.score)
        if det.label:
            self._vote(tr, det.label, det.label_score or det.score)
        if det.source is not DetectionSource.MOTION:   # a model saw it (sweep or fused look)
            tr.ai_hits += 1
            tr.ai_miss_run = 0
            tr.last_verified = t
        if tr.state is TrackState.TENTATIVE and tr.hits >= self.config.n_init:
            tr.state = TrackState.CONFIRMED
            self.events.append(("track_confirmed", tr.id, f"confirmed after {tr.hits} hits"))
        elif tr.state is TrackState.COASTING:
            tr.state = TrackState.CONFIRMED

    def _miss(self, tr: _Track, t: float) -> None:
        tr.misses += 1
        tr.score *= 0.85
        if tr.state is TrackState.CONFIRMED:
            tr.state = TrackState.COASTING

    def _spawn(self, det: Detection, t: float) -> None:
        tr = _Track(self._next_id, det, t, self.config, self._meas_cov(det))
        self._next_id += 1
        self._tracks.append(tr)

    def _expired(self, tr: _Track, t: float) -> bool:
        if tr.state is TrackState.TENTATIVE:
            gone = tr.misses >= 1
        else:
            gone = (t - tr.last_seen) > self.config.max_coast_s
        if not gone and tr.misses and self._bounds is not None:
            cx, cy = tr.kf.center                         # left the view: nothing more to see
            gone = not (0.0 <= cx <= self._bounds[0] and 0.0 <= cy <= self._bounds[1])
        if gone and tr.state is not TrackState.TENTATIVE:
            self.events.append(("track_lost", tr.id, f"no detections for {t - tr.last_seen:.2f}s"))
        return gone

    def _vote(self, tr: _Track, label: str, score: float) -> None:
        decay = self.config.label_decay
        for k in tr.labels:
            tr.labels[k] *= decay
        tr.labels[label] = tr.labels.get(label, 0.0) + float(score)

    def _find(self, track_id: int) -> _Track | None:
        return next((tr for tr in self._tracks if tr.id == track_id), None)
