"""Budgeted vision-model integration: contract, backends, scheduling, execution, fusion."""
from . import backends  # noqa: F401  (registers built-in models)
from .executor import AsyncExecutor, JobResult, SyncExecutor
from .fusion import fuse
from .model import Crop, ModelCard, VisionModel, nms
from .scheduler import AttentionScheduler, CostModel, Job, Plan, SchedulerConfig

__all__ = [
    "AsyncExecutor", "AttentionScheduler", "CostModel", "Crop", "Job", "JobResult", "ModelCard", "Plan",
    "SchedulerConfig", "SyncExecutor", "VisionModel", "fuse", "nms",
]
