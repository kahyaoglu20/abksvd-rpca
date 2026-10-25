"""Stage composition and the real-time loop.

``Pipeline`` and ``Runner`` are imported lazily: :mod:`abksvd.config`
depends on the background stage's settings, and the engine depends on the
configuration, so eager imports here would be circular.
"""
from .background import BackgroundConfig, BackgroundModel, BackgroundStep

__all__ = ["BackgroundConfig", "BackgroundModel", "BackgroundStep", "Pipeline", "Runner", "result_to_json"]


def __getattr__(name: str):
    if name == "Pipeline":
        from .engine import Pipeline
        return Pipeline
    if name in ("Runner", "result_to_json"):
        from . import runner
        return getattr(runner, name)
    raise AttributeError(name)
