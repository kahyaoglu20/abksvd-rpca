"""Plugin registries.

Sources (sensors), modalities (how a sensor's samples become a 2-D signal)
and vision models are looked up by name. Built-ins register themselves with
a decorator; third-party packages register through Python entry points in
the groups ``abksvd.sources``, ``abksvd.modalities`` and ``abksvd.models``,
so adding a new lidar, radar or detector never requires editing this
package::

    # in your package's pyproject.toml
    [project.entry-points."abksvd.sources"]
    "acme.lidar" = "acme_abksvd.lidar:AcmeLidarSource"

A plugin class may define ``available() -> tuple[bool, str]`` as a
classmethod to report missing drivers or libraries without being constructed.
"""
from __future__ import annotations

import difflib
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from typing import Any, Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class PluginInfo:
    name: str
    target: str
    available: bool
    reason: str
    origin: str           # "builtin" or the distribution that provides it


class Registry(Generic[T]):
    def __init__(self, kind: str, group: str) -> None:
        self.kind = kind
        self.group = group
        self._items: dict[str, Callable[..., T]] = {}
        self._origin: dict[str, str] = {}
        self._entry_points_loaded = False

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def deco(obj: Callable[..., T]) -> Callable[..., T]:
            self.add(name, obj)
            return obj
        return deco

    def add(self, name: str, obj: Callable[..., T], origin: str = "builtin") -> None:
        if name in self._items and self._items[name] is not obj:
            raise ValueError(f"{self.kind} {name!r} is already registered")
        self._items[name] = obj
        self._origin[name] = origin

    def get(self, name: str) -> Callable[..., T]:
        self._load_entry_points()
        try:
            return self._items[name]
        except KeyError:
            hint = difflib.get_close_matches(name, self._items, n=1)
            extra = f"; did you mean {hint[0]!r}?" if hint else ""
            raise KeyError(f"unknown {self.kind} {name!r}{extra} (known: {', '.join(sorted(self._items))})") from None

    def create(self, name: str, **params: Any) -> T:
        factory = self.get(name)
        try:
            return factory(**params)
        except TypeError as exc:      # wrong or missing parameters: a configuration error, not a crash
            raise ValueError(f"{self.kind} {name!r}: {exc}") from None

    def names(self) -> list[str]:
        self._load_entry_points()
        return sorted(self._items)

    def describe(self) -> list[PluginInfo]:
        out = []
        for name in self.names():
            obj = self._items[name]
            ok, reason = True, ""
            probe = getattr(obj, "available", None)
            if callable(probe):
                try:
                    ok, reason = probe()
                except Exception as exc:  # a broken probe must not break the listing
                    ok, reason = False, f"availability check failed: {exc}"
            target = f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', obj)}"
            out.append(PluginInfo(name, target, bool(ok), reason, self._origin[name]))
        return out

    def _load_entry_points(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        for ep in metadata.entry_points(group=self.group):
            if ep.name in self._items:
                continue
            try:
                origin = ep.dist.name if getattr(ep, "dist", None) else "entry-point"
                self.add(ep.name, ep.load(), origin=origin)
            except Exception as exc:
                # Register a stub that explains the failure instead of hiding it.
                self.add(ep.name, _broken(ep.name, ep.value, exc), origin="entry-point")


def _broken(name: str, target: str, exc: Exception) -> Callable[..., Any]:
    def factory(**_: Any) -> Any:
        raise RuntimeError(f"plugin {name!r} ({target}) failed to load: {exc}")
    factory.available = lambda: (False, f"failed to load: {exc}")  # type: ignore[attr-defined]
    return factory


SOURCES: Registry[Any] = Registry("source", "abksvd.sources")
MODALITIES: Registry[Any] = Registry("modality", "abksvd.modalities")
MODELS: Registry[Any] = Registry("model", "abksvd.models")
