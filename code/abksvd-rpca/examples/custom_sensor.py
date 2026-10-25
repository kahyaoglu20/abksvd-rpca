"""Adding a sensor: a low-resolution thermal array as a plugin, in one file.

Run it:  python examples/custom_sensor.py

A 32×24 thermopile array (MLX90640-class, I²C) is a typical cheap edge
sensor. Supporting it takes a *source* — how frames arrive — and reuses the
built-in ``thermal`` modality for the physics. Nothing in the package is
edited. To ship it as a package instead of a script, declare an entry point::

    [project.entry-points."abksvd.sources"]
    "acme.thermal-array" = "acme_sensors.thermal:ThermalArraySource"
"""
from __future__ import annotations

import math
import time

import numpy as np

from abksvd.config import Config
from abksvd.pipeline.engine import Pipeline
from abksvd.registry import SOURCES
from abksvd.sensors import Source, SourceInfo


@SOURCES.register("acme.thermal-array")
class ThermalArraySource(Source):
    """32×24 thermopile frames in centi-kelvin (uint16).

    Without hardware it synthesises a warm room with a person walking
    through, so the example runs anywhere. With hardware, ``_read`` would
    call the vendor driver instead (e.g. ``self.device.get_frame()``).
    """

    def __init__(self, fps: float = 8.0, frames: int = 400, seed: int = 0) -> None:
        super().__init__()
        self.limit = frames
        self.rng = np.random.default_rng(seed)
        self.info = SourceInfo("acme.thermal-array", modality="thermal", fps=fps, frames=frames)
        yy, xx = np.mgrid[0:24, 0:32]
        self._room = 29315 + 150 * np.sin(xx / 6.0) + 80 * (yy / 24.0)     # ~20 °C, with a radiator gradient
        self._yy, self._xx = yy, xx

    def _read(self):
        i = self._index
        if i >= self.limit:
            return None
        t = i / self.info.fps
        frame = self._room + 12.0 * self.rng.standard_normal(self._room.shape)   # NETD ≈ 0.12 K
        cx, cy = (t * 4.0) % 40 - 4, 12 + 3 * math.sin(t)                      # a person crossing
        body = np.exp(-(((self._xx - cx) / 1.6) ** 2 + ((self._yy - cy) / 3.0) ** 2))
        frame += 1200.0 * body                                                 # ~12 K warmer than the room
        objects = [] if not -2 < cx < 34 else [
            {"id": 1, "label": "person", "bbox": (cx - 2.5, cy - 4.5, cx + 2.5, cy + 4.5), "moving": True}]
        return frame.astype(np.uint16), None, {"objects": objects}


def main() -> None:
    cfg = Config.load(None, [
        'source.kind="acme.thermal-array"',
        "realtime=false",
        "background.bootstrap_frames=10",
        "background.bootstrap_stride=2",
        "track.n_init=2",
    ])
    pipeline, source = Pipeline.from_config(cfg)
    t0 = time.perf_counter()
    seen = 0
    for frame in source:
        result = pipeline.process(frame)
        confirmed = [t for t in result.tracks if t.state.value == "confirmed"]
        seen += bool(confirmed)
        if frame.index % 50 == 0 and confirmed:
            t = confirmed[0]
            x = 0.5 * (t.bbox[0] + t.bbox[2])
            print(f"frame {frame.index:3d}  track #{t.id} at x = {x:5.1f} px, {t.velocity[0]:+.1f} px/s")
    ms = (time.perf_counter() - t0) * 1e3 / max(pipeline.frames, 1)
    print(f"{pipeline.frames} frames, {ms:.2f} ms per frame, person tracked in {seen} of them")


if __name__ == "__main__":
    main()
