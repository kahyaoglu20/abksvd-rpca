"""Hardware awareness: device profiles, telemetry, and the service-level governor."""
from .governor import DEFAULT_LEVELS, Governor, GovernorConfig, LevelSpec
from .profile import DeviceProfile, board_model, builtin_profiles, detect, load_profile
from .telemetry import SimulatedThermal, SysfsTelemetry, TelemetrySample

__all__ = [
    "DEFAULT_LEVELS", "DeviceProfile", "Governor", "GovernorConfig", "LevelSpec", "SimulatedThermal",
    "SysfsTelemetry", "TelemetrySample", "board_model", "builtin_profiles", "detect", "load_profile",
]
