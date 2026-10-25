"""Device profiles: everything board-specific, as data.

A profile says how many threads to give BLAS and ONNX Runtime, which
execution providers to prefer, where the board reports temperature and
power, when it throttles, how large the work grid may be, and which
service levels the governor may use. Supporting a new board means writing
one small TOML file — no code. Built-in profiles live in
``abksvd/platform/profiles/``; ``--device path/to/board.toml`` loads any other.

Profiles marked ``verified = false`` are reasoned from vendor documentation
and have not been measured on the hardware; treat their numbers as a
starting point and calibrate with ``abksvd bench`` on the device.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from importlib import resources

from .governor import DEFAULT_LEVELS, LevelSpec

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None


@dataclass(slots=True)
class DeviceProfile:
    name: str
    description: str = ""
    verified: bool = False
    match: list[str] = field(default_factory=list)       # substrings of the board's model string
    threads: int = 0                                     # 0: library default
    max_pixels: int = 20_000
    onnx_providers: list[str] = field(default_factory=lambda: ["CPUExecutionProvider"])
    thermal_zones: list[str] = field(default_factory=list)
    power_rails: list[str] = field(default_factory=list)
    power_scale: float = 1e-3
    throttle_c: float = 80.0
    resume_c: float = 70.0
    levels: tuple[LevelSpec, ...] = DEFAULT_LEVELS


def builtin_profiles() -> dict[str, DeviceProfile]:
    out = {}
    folder = resources.files(__package__) / "profiles"
    for entry in folder.iterdir():
        if entry.name.endswith(".toml"):
            prof = _from_toml_text(entry.read_text(encoding="utf-8"))
            out[prof.name] = prof
    return out


def load_profile(name_or_path: str = "auto") -> DeviceProfile:
    """``auto`` detects the board; a name selects a built-in; a path loads a TOML file."""
    if name_or_path.endswith(".toml") or os.sep in name_or_path or "/" in name_or_path:
        with open(name_or_path, encoding="utf-8") as fh:
            return _from_toml_text(fh.read())
    profiles = builtin_profiles()
    if name_or_path == "auto":
        return detect(profiles)
    try:
        return profiles[name_or_path]
    except KeyError:
        raise KeyError(f"unknown device profile {name_or_path!r}; built-in: {', '.join(sorted(profiles))}") from None


def board_model() -> str:
    """The board's self-description (device tree on ARM Linux), or the platform string."""
    for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            with open(path, "rb") as fh:
                return fh.read().decode("utf-8", "replace").strip("\x00\n ")
        except OSError:
            continue
    return f"{sys.platform} {os.uname().machine if hasattr(os, 'uname') else ''}".strip()


def detect(profiles: dict[str, DeviceProfile] | None = None) -> DeviceProfile:
    profiles = profiles or builtin_profiles()
    model = board_model().lower()
    for prof in profiles.values():
        if any(m.lower() in model for m in prof.match):
            return prof
    return profiles["generic"]


def _from_toml_text(text: str) -> DeviceProfile:
    if tomllib is None:  # pragma: no cover
        raise RuntimeError("reading TOML profiles on Python 3.10 needs: pip install tomli")
    data = tomllib.loads(text)
    levels = tuple(LevelSpec(**lv) for lv in data.pop("levels", [])) or DEFAULT_LEVELS
    known = set(DeviceProfile.__dataclass_fields__) - {"levels"}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown device profile keys: {', '.join(sorted(unknown))}")
    return DeviceProfile(levels=levels, **data)
