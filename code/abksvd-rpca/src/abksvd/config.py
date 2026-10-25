"""Typed configuration.

One tree of dataclasses, one per stage, each validating itself. Files are
TOML (or JSON); any value can be overridden from the command line with
``--set section.key=value``. Unknown keys are errors with a suggestion —
a misspelt threshold that is silently ignored is worse than a crash.

Precedence: built-in defaults < device profile < config file < ``--set``.
"""
from __future__ import annotations

import dataclasses
import difflib
import json
import sys
from dataclasses import dataclass, field
from typing import Any

from .detect import DetectorConfig
from .perception.scheduler import SchedulerConfig
from .pipeline.background import BackgroundConfig
from .platform.governor import GovernorConfig
from .track import TrackerConfig

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None


class ConfigError(ValueError):
    pass


@dataclass(slots=True)
class PluginSpec:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AIConfig:
    enabled: bool = False
    mode: str = "sync"                       # sync | async
    model: PluginSpec | None = None
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    fusion_iou: float = 0.2
    min_score: float = 0.35                  # unmatched model detections below this are dropped

    def validate(self) -> None:
        if self.mode not in ("sync", "async"):
            raise ConfigError("ai.mode must be 'sync' or 'async'")
        if self.enabled and self.model is None:
            raise ConfigError("ai.enabled is true but no ai.model is configured")


@dataclass(slots=True)
class DeviceConfig:
    profile: str = "auto"                    # auto | built-in name | path to a .toml profile
    simulate_thermal: bool = False           # drive the governor with a thermal model (demos, tests)
    telemetry_every: int = 15                # frames between sysfs reads


@dataclass(slots=True)
class GuiConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    token: str | None = None                 # required for control requests when set
    max_width: int = 960                     # frames are downscaled for the browser above this


@dataclass(slots=True)
class Config:
    source: PluginSpec = field(default_factory=lambda: PluginSpec("synthetic.camera"))
    modality: str | None = None              # None: the source's own modality
    modality_params: dict[str, Any] = field(default_factory=dict)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    detect: dict[str, Any] = field(default_factory=dict)   # overrides on top of the modality's defaults
    track: TrackerConfig = field(default_factory=TrackerConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    governor: GovernorConfig = field(default_factory=GovernorConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    gui: GuiConfig = field(default_factory=GuiConfig)
    realtime: bool = True                    # pace recorded/synthetic sources at their native rate
    max_frames: int | None = None
    record: str | None = None                # JSON-lines output of tracks and stats

    # ------------------------------------------------------------ construction

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        cfg = _build(cls, data, "")
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | None = None, overrides: list[str] | None = None) -> Config:
        data: dict[str, Any] = {}
        if path:
            data = read_file(path)
        for item in overrides or []:
            key, _, raw = item.partition("=")
            if not key or not _:
                raise ConfigError(f"override {item!r} must look like section.key=value")
            _assign(data, key.strip().split("."), _parse_value(raw.strip()))
        return cls.from_dict(data)

    def validate(self) -> None:
        if self.detect:
            names = [f.name for f in dataclasses.fields(DetectorConfig)]
            for key in self.detect:
                if key not in names:
                    hint = difflib.get_close_matches(key, names, n=1)
                    raise ConfigError(f"unknown setting 'detect.{key}'" + (f"; did you mean {hint[0]!r}?" if hint else ""))
            DetectorConfig(**self.detect).validate()
        for part in (self.background, self.track, self.ai, self.governor, self.ai.scheduler):
            part.validate()

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def read_file(path: str) -> dict[str, Any]:
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    if tomllib is None:  # pragma: no cover
        raise ConfigError("reading TOML on Python 3.10 needs: pip install tomli")
    with open(path, "rb") as fh:
        return tomllib.load(fh)


_NESTED: dict[tuple[type, str], type] = {
    (Config, "source"): PluginSpec, (Config, "background"): BackgroundConfig,
    (Config, "track"): TrackerConfig, (Config, "ai"): AIConfig, (Config, "governor"): GovernorConfig,
    (Config, "device"): DeviceConfig, (Config, "gui"): GuiConfig,
    (AIConfig, "model"): PluginSpec, (AIConfig, "scheduler"): SchedulerConfig,
}


def _default(f: dataclasses.Field) -> Any:
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:
        return f.default_factory()
    return None


def _build(cls: type, data: Any, path: str, base: Any = None) -> Any:
    """Build ``cls`` from a table; keys not given fall back to ``base`` (the parent's default)."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'} must be a table, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    kwargs = {} if base is None else {n: getattr(base, n) for n in fields}
    for key, value in data.items():
        where = f"{path}.{key}" if path else key
        if key not in fields:
            hint = difflib.get_close_matches(key, list(fields), n=1)
            raise ConfigError(f"unknown setting {where!r}" + (f"; did you mean {hint[0]!r}?" if hint else ""))
        sub = _NESTED.get((cls, key))
        if sub is not None and value is not None:
            if sub is PluginSpec and isinstance(value, str):
                value = {"kind": value}
            value = _build(sub, value, where, _default(fields[key]))
        kwargs[key] = value
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ConfigError(f"{path or 'config'}: {exc}") from None


def _assign(tree: dict[str, Any], keys: list[str], value: Any) -> None:
    for k in keys[:-1]:
        if isinstance(tree.get(k), str):          # plugin shorthand `model="x"`, then `model.params=…`
            tree[k] = {"kind": tree[k]}
        tree = tree.setdefault(k, {})
        if not isinstance(tree, dict):
            raise ConfigError(f"cannot set {'.'.join(keys)}: {k} is not a table")
    tree[keys[-1]] = value


def _parse_value(raw: str) -> Any:
    """TOML literal if it parses (numbers, booleans, arrays, inline tables), else a bare string."""
    if tomllib is not None:
        try:
            return tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            pass
    return raw
