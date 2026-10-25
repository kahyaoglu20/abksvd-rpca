"""Built-in modalities: camera, thermal, radar range–Doppler, lidar bird's-eye view."""
from __future__ import annotations

import numpy as np

from ..registry import MODALITIES
from ..types import Frame
from .base import Modality, stretch_to_uint8

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _as_float(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) * (1.0 / 255.0)
    if img.dtype == np.uint16:
        return img.astype(np.float32) * (1.0 / 65535.0)
    return img.astype(np.float32, copy=False)


@MODALITIES.register("camera")
class CameraModality(Modality):
    """Visible-light cameras. Luma is close to linear-plus-Gaussian after sensor gamma."""

    name = "camera"
    detect_defaults = {"polarity": "both", "method": "threshold"}
    noise_floor = 0.5 / 255.0           # 8-bit quantisation

    def signal(self, frame: Frame) -> np.ndarray:
        img = np.asarray(frame.data)
        if img.ndim == 3:
            if img.shape[2] == 1:
                return _as_float(img[..., 0])
            return _as_float(img[..., :3]) @ _LUMA
        return _as_float(img)

    def display(self, frame: Frame) -> np.ndarray:
        img = np.asarray(frame.data)
        if img.dtype == np.uint8:
            return img if img.ndim == 2 or img.shape[2] == 3 else img[..., :3]
        return (np.clip(_as_float(img), 0.0, 1.0) * 255).astype(np.uint8)

    def ai_image(self, frame: Frame) -> np.ndarray:
        img = self.display(frame)
        return np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img


@MODALITIES.register("thermal")
class ThermalModality(Modality):
    """Radiometric or raw LWIR cores (uint16 counts or kelvin floats).

    Targets are usually hotter than the scene, hence positive polarity. The
    signal stays in raw counts — automatic gain control (AGC) is applied only
    for display and for vision models, never to the signal itself.
    """

    name = "thermal"
    detect_defaults = {"polarity": "positive", "method": "threshold"}
    noise_floor = 0.5                   # one raw count

    def signal(self, frame: Frame) -> np.ndarray:
        img = np.asarray(frame.data)
        return (img[..., 0] if img.ndim == 3 else img).astype(np.float32)

    def ai_image(self, frame: Frame) -> np.ndarray:
        g = self.display(frame)
        return np.repeat(g[..., None], 3, axis=2)


@MODALITIES.register("radar")
class RadarModality(Modality):
    """Range–Doppler maps (complex I/Q or power), rows = range, columns = Doppler.

    Sea and ground clutter is multiplicative speckle on a slowly varying
    texture; in decibels it becomes additive, and the static clutter ridge is
    low-rank over time — exactly the model's assumption. Detection uses local
    CA-CFAR because clutter power varies strongly with range and Doppler.
    """

    name = "radar"
    detect_defaults = {"polarity": "positive", "method": "cfar", "merge_radius": 1}
    noise_floor = 0.5                   # dB

    def __init__(self, floor_db: float = -60.0) -> None:
        self.floor = 10.0 ** (floor_db / 10.0)

    def signal(self, frame: Frame) -> np.ndarray:
        x = np.asarray(frame.data)
        power = (x.real ** 2 + x.imag ** 2) if np.iscomplexobj(x) else np.abs(x).astype(np.float64)
        return (10.0 * np.log10(power + self.floor)).astype(np.float32)


@MODALITIES.register("lidar")
class LidarBEVModality(Modality):
    """Point clouds (N×3+, metres, sensor frame) binned into a bird's-eye-view grid.

    Cell value is ``log(1 + points above the ground band)``: static
    structure (walls, poles, parked cars) is constant across sweeps — low
    rank — while movers appear as sparse changes. Ego-motion must be removed
    upstream (odometry) for a moving platform; the grid is sensor-centred.
    """

    name = "lidar"
    detect_defaults = {"polarity": "both", "method": "threshold", "merge_radius": 2}
    noise_floor = 0.35                  # about one point in log(1 + count) near low counts

    def __init__(self, extent_m: float = 25.0, cell_m: float = 0.25, z_min: float = 0.3,
                 z_max: float = 3.0) -> None:
        self.extent, self.cell = float(extent_m), float(cell_m)
        self.z_min, self.z_max = float(z_min), float(z_max)
        self.size = int(round(2 * self.extent / self.cell))

    def signal(self, frame: Frame) -> np.ndarray:
        pts = np.asarray(frame.data, dtype=np.float32)
        keep = (pts[:, 2] > self.z_min) & (pts[:, 2] < self.z_max)
        gx = ((pts[keep, 0] + self.extent) / self.cell).astype(np.int64)
        gy = ((self.extent - pts[keep, 1]) / self.cell).astype(np.int64)  # +y points up the image
        ok = (gx >= 0) & (gx < self.size) & (gy >= 0) & (gy < self.size)
        counts = np.bincount(gy[ok] * self.size + gx[ok], minlength=self.size * self.size)
        return np.log1p(counts.reshape(self.size, self.size).astype(np.float32))

    def display(self, frame: Frame) -> np.ndarray:
        return stretch_to_uint8(self.signal(frame), 0.0, 99.9)

    def to_grid(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Metres in the sensor frame → BEV pixel coordinates."""
        return (x_m + self.extent) / self.cell, (self.extent - y_m) / self.cell
