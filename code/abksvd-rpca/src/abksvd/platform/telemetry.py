"""Reading the board: temperature, power, load.

On Linux SoCs the kernel exposes everything needed in sysfs: thermal zones
(``/sys/class/thermal/thermal_zone*/temp``, millidegrees) and, on boards
with power monitors (Jetson INA3221, many RK3588 PMICs), rail power. Paths
differ per board, so they come from the device profile. On desktops and
other operating systems the readers simply report ``None``.

``SimulatedThermal`` is a first-order RC model of a passively cooled board,
driven by the pipeline's own utilisation. It exists to exercise the
governor's thermal path on machines that never get hot (and in tests).
"""
from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass


@dataclass(slots=True)
class TelemetrySample:
    temp_c: float | None = None
    power_w: float | None = None
    load: float | None = None        # 1-minute load average per core
    source: str = "none"


class SysfsTelemetry:
    def __init__(self, thermal_zones: list[str] | None = None, power_rails: list[str] | None = None,
                 power_scale: float = 1e-3) -> None:
        zones = thermal_zones or ["/sys/class/thermal/thermal_zone*/temp"]
        self.zone_files = sorted({f for pattern in zones for f in glob.glob(pattern)})
        self.rail_files = sorted({f for pattern in (power_rails or []) for f in glob.glob(pattern)})
        self.power_scale = float(power_scale)   # sysfs units → watts (mW → W by default)

    @property
    def active(self) -> bool:
        return bool(self.zone_files or self.rail_files)

    def read(self) -> TelemetrySample:
        temps = [v / 1000.0 for v in map(_read_number, self.zone_files) if v is not None and v > 0]
        power = [v * self.power_scale for v in map(_read_number, self.rail_files) if v is not None]
        load = None
        if hasattr(os, "getloadavg"):
            try:
                load = os.getloadavg()[0] / max(os.cpu_count() or 1, 1)
            except OSError:
                load = None
        return TelemetrySample(max(temps) if temps else None, sum(power) if power else None, load,
                               "sysfs" if self.active else "none")


class SimulatedThermal:
    """``C·dT/dt = P(u) − (T − T_amb)/R`` with ``P(u) = P_idle + u·(P_max − P_idle)``.

    Defaults resemble a fanless 5–10 W module: ~25 s thermal time constant,
    ~95 °C steady state at full load in a 30 °C enclosure.
    """

    def __init__(self, ambient_c: float = 30.0, p_idle_w: float = 2.0, p_max_w: float = 9.0,
                 r_c_per_w: float = 7.0, tau_s: float = 25.0) -> None:
        self.ambient, self.p_idle, self.p_max = ambient_c, p_idle_w, p_max_w
        self.r, self.tau = r_c_per_w, tau_s
        self.temp = ambient_c + p_idle_w * r_c_per_w
        self.power = p_idle_w

    def step(self, utilization: float, dt: float) -> None:
        u = min(max(utilization, 0.0), 1.0)
        self.power = self.p_idle + u * (self.p_max - self.p_idle)
        target = self.ambient + self.power * self.r
        self.temp = target + (self.temp - target) * math.exp(-max(dt, 0.0) / self.tau)

    def read(self) -> TelemetrySample:
        return TelemetrySample(self.temp, self.power, None, "simulated")


def _read_number(path: str) -> float | None:
    try:
        with open(path, encoding="ascii") as fh:
            return float(fh.read().strip().split()[0])
    except (OSError, ValueError, IndexError):
        return None
