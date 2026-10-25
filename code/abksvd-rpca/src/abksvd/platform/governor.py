"""The governor: closed-loop control of how much work each frame gets.

Edge boards fail in two slow ways: they fall behind the sensor (frame time
creeps above the frame period) and they heat up until the SoC throttles
itself — at which point everything gets slower at once. The governor
watches both and moves along a *ladder of service levels*, each a coherent
bundle of cheaper choices (coarser grid, sparser model updates, fewer or no
neural-network looks, frame skipping), rather than tweaking knobs one by one.

Control law (a Schmitt trigger on two signals):

* step **down** (cheaper) after ``down_frames`` consecutive frames above
  ``down_util`` of the period, or immediately when the temperature reaches
  ``throttle_c``;
* step **up** only after ``up_hold_s`` seconds below ``up_util`` and with
  the temperature under ``resume_c``;
* never move twice within ``cooldown_s``.

The gap between the thresholds is what keeps the level from oscillating —
the same idea the original design applied to Krylov depth, now applied
where it actually controls the cost of the whole pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LevelSpec:
    name: str
    grid_scale: int = 1            # work-grid coarsening (×)
    learn_every: int = 1           # background model update cadence (frames)
    ai_roi: bool = True            # targeted model looks allowed
    ai_keyframe_scale: float = 1.0 # multiplier on the sweep period; 0 disables sweeps
    ai_budget_frac: float = 0.5    # share of the frame period models may use
    frame_stride: int = 1          # process every n-th frame


DEFAULT_LEVELS: tuple[LevelSpec, ...] = (
    LevelSpec("full"),
    LevelSpec("balanced", ai_keyframe_scale=2.0, ai_budget_frac=0.35),
    LevelSpec("economy", learn_every=2, ai_keyframe_scale=0.0, ai_budget_frac=0.25),
    LevelSpec("low-power", grid_scale=2, learn_every=2, ai_roi=False, ai_keyframe_scale=0.0, ai_budget_frac=0.0),
    LevelSpec("survival", grid_scale=2, learn_every=3, ai_roi=False, ai_keyframe_scale=0.0, ai_budget_frac=0.0,
              frame_stride=2),
)


@dataclass(slots=True)
class GovernorConfig:
    target_fps: float = 0.0        # 0: follow the source's rate (or thermal only, offline)
    down_util: float = 0.9
    up_util: float = 0.6
    down_frames: int = 3
    up_hold_s: float = 3.0
    cooldown_s: float = 1.0
    throttle_c: float | None = None  # None: from the device profile
    resume_c: float | None = None
    start_level: int = 0

    def validate(self) -> None:
        if not 0.0 < self.up_util < self.down_util:
            raise ValueError("governor: need 0 < up_util < down_util")
        if self.resume_c is not None and self.throttle_c is not None and self.resume_c >= self.throttle_c:
            raise ValueError("governor: resume_c must be below throttle_c")


class Governor:
    def __init__(self, config: GovernorConfig | None = None, levels: tuple[LevelSpec, ...] = DEFAULT_LEVELS
                 ) -> None:
        self.config = config or GovernorConfig()
        self.config.validate()
        if not levels:
            raise ValueError("governor needs at least one level")
        self.levels = levels
        self.level = min(max(self.config.start_level, 0), len(levels) - 1)
        self.pinned: int | None = None
        self.utilization = 0.0
        self._over = 0
        self._calm_since: float | None = None
        self._last_change = float("-inf")
        self._period: float | None = None

    @property
    def spec(self) -> LevelSpec:
        return self.levels[self.level]

    def set_period(self, fps: float) -> None:
        """Frame period from the sensor, unless the configuration fixes a target rate."""
        rate = self.config.target_fps or fps
        self._period = 1.0 / rate if rate and rate > 0 else None

    @property
    def period(self) -> float | None:
        return self._period

    def pin(self, level: int | None) -> None:
        """Operator override: hold a level (``None`` returns control to the loop)."""
        self.pinned = None if level is None else min(max(int(level), 0), len(self.levels) - 1)
        if self.pinned is not None:
            self.level = self.pinned

    def observe(self, busy_s: float, t: float, temp_c: float | None = None) -> str | None:
        """Feed one frame's processing time; returns a message when the level changes."""
        cfg = self.config
        if self._period:
            u = busy_s / self._period
            self.utilization += 0.3 * (u - self.utilization)
        if self.pinned is not None:
            return None
        throttle = 80.0 if cfg.throttle_c is None else cfg.throttle_c
        resume = throttle - 10.0 if cfg.resume_c is None else cfg.resume_c
        hot = temp_c is not None and temp_c >= throttle
        cool = temp_c is None or temp_c < resume
        self._over = self._over + 1 if self._period and self.utilization > cfg.down_util else 0
        if self.utilization < cfg.up_util and cool:
            self._calm_since = t if self._calm_since is None else self._calm_since
        else:
            self._calm_since = None
        if t - self._last_change < cfg.cooldown_s:
            return None
        if (hot or self._over >= cfg.down_frames) and self.level < len(self.levels) - 1:
            return self._move(+1, t, "temperature %.0f °C" % temp_c if hot else "frame time %.0f%% of budget"
                              % (100 * self.utilization))
        if self._calm_since is not None and t - self._calm_since >= cfg.up_hold_s and self.level > 0:
            return self._move(-1, t, "headroom regained")
        return None

    def _move(self, step: int, t: float, why: str) -> str:
        self.level += step
        self._last_change = t
        self._over = 0
        self._calm_since = None
        direction = "down to" if step > 0 else "up to"
        return f"service level {direction} L{self.level} '{self.spec.name}' ({why})"
