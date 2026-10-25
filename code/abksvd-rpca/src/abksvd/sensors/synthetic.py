"""Synthetic sensors with exact ground truth.

They exist so that every claim this package makes can be measured: each
frame carries ``meta["objects"]`` (id, label, box) and, for the camera,
``meta["fg_mask"]``. Scenarios are chosen to exercise specific failure
modes of background-subtraction systems:

=============  ==============================================================
crossing       steady traffic, pedestrians and a small fast drone
stop-and-go    a traffic light: queued cars stand still for seconds (ghosting)
clutter        wind-blown trees and a shimmering pond (dynamic background)
low-light      3× noise, lower contrast
jitter         camera vibration of ±2 px (needs stabilisation)
lights         slow global gain drift, then a floodlight switches on (scene change)
=============  ==============================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..registry import SOURCES
from .base import Source, SourceInfo


def _smooth_noise(rng: np.random.Generator, h: int, w: int, cell: int) -> np.ndarray:
    """Band-limited noise in [−1, 1] by bilinear upsampling of a coarse random grid."""
    gh, gw = h // cell + 2, w // cell + 2
    g = rng.uniform(-1, 1, (gh, gw)).astype(np.float32)
    ys = np.linspace(0, gh - 1.001, h)
    xs = np.linspace(0, gw - 1.001, w)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    a = g[y0][:, x0] * (1 - fx) + g[y0][:, x0 + 1] * fx
    b = g[y0 + 1][:, x0] * (1 - fx) + g[y0 + 1][:, x0 + 1] * fx
    return (a * (1 - fy) + b * fy).astype(np.float32)


@dataclass
class _Actor:
    id: int
    label: str
    x: float              # centre, pixels
    y: float
    vx: float             # pixels / s (cruise velocity)
    vy: float
    w: float
    h: float
    color: tuple[float, float, float]
    lane: int = -1        # cars only
    speed: float = 1.0    # current fraction of cruise speed


@SOURCES.register("synthetic.camera")
class SyntheticCamera(Source):
    """A top-down street scene: roads, buildings, parking, trees, traffic."""

    SCENARIOS = ("crossing", "stop-and-go", "clutter", "low-light", "jitter", "lights")

    def __init__(self, width: int = 320, height: int = 240, fps: float = 30.0, scenario: str = "crossing",
                 frames: int | None = None, noise: float = 0.012, seed: int = 7) -> None:
        super().__init__()
        if scenario not in self.SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose from {self.SCENARIOS}")
        if width < 64 or height < 48:
            raise ValueError("synthetic camera needs at least 64×48 pixels")
        self.w, self.h, self.fps = int(width), int(height), float(fps)
        self.scenario = scenario
        self.noise = noise * (3.0 if scenario == "low-light" else 1.0)
        self.contrast = 0.55 if scenario == "low-light" else 1.0
        self.limit = frames
        self.rng = np.random.default_rng(seed)
        self.info = SourceInfo(f"synthetic.camera:{scenario}", "camera", self.fps, frames,
                               extra={"scenario": scenario, "size": (self.h, self.w)})
        self._yy, self._xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self._lanes = self._make_lanes()
        self._bg, self._trees, self._pond = self._paint()
        self._actors: list[_Actor] = []
        self._next_id = 1
        self._spawn_clock = 0.0
        for _ in range(sum(self._quota().values())):
            self._spawn(initial=True)

    # ------------------------------------------------------------- geometry

    def _make_lanes(self) -> list[dict]:
        W, H = self.w, self.h
        return [  # direction, fixed coordinate, travel axis
            {"axis": "x", "dir": +1, "c": 0.545 * H, "stop": 0.60 * W},
            {"axis": "x", "dir": -1, "c": 0.455 * H, "stop": 0.80 * W},
            {"axis": "y", "dir": +1, "c": 0.670 * W, "stop": 0.36 * H},
            {"axis": "y", "dir": -1, "c": 0.730 * W, "stop": 0.64 * H},
        ]

    def _paint(self):
        W, H, rng = self.w, self.h, self.rng
        yy, xx = self._yy, self._xx
        img = np.empty((H, W, 3), np.float32)
        grass = 0.06 * _smooth_noise(rng, H, W, max(8, W // 20)) + 0.025 * _smooth_noise(rng, H, W, 3)
        img[:] = np.array([0.30, 0.42, 0.22], np.float32)
        img += grass[..., None] * np.array([0.8, 1.0, 0.6], np.float32)

        def fill(mask, rgb, texture=0.0):
            tex = texture * _smooth_noise(rng, H, W, 2)[..., None] if texture else 0.0
            img[mask] = (np.array(rgb, np.float32) + tex)[mask] if texture else np.array(rgb, np.float32)

        road_h = (yy > 0.40 * H) & (yy < 0.60 * H)
        road_v = (xx > 0.64 * W) & (xx < 0.76 * W)
        walk = (((yy > 0.36 * H) & (yy < 0.64 * H)) | ((xx > 0.61 * W) & (xx < 0.79 * W))) & ~(road_h | road_v)
        fill(walk, (0.60, 0.59, 0.56), 0.02)
        fill(road_h | road_v, (0.30, 0.30, 0.32), 0.025)
        # Lane markings and a crosswalk.
        dash = ((xx // max(4, W // 40)) % 2 == 0) & (np.abs(yy - 0.50 * H) < max(0.6, H / 240)) & ~road_v
        dash |= ((yy // max(4, H // 30)) % 2 == 0) & (np.abs(xx - 0.70 * W) < max(0.6, W / 320)) & ~road_h
        cross = road_h & (xx > 0.585 * W) & (xx < 0.625 * W) & ((yy // max(2, H // 60)) % 2 == 0)
        fill(dash | cross, (0.86, 0.86, 0.80))
        # Buildings with cast shadows.
        for x0, y0, x1, y1, rgb in [(0.05, 0.05, 0.30, 0.30, (0.56, 0.50, 0.46)),
                                    (0.36, 0.04, 0.56, 0.26, (0.46, 0.48, 0.54)),
                                    (0.82, 0.06, 0.97, 0.32, (0.62, 0.58, 0.50))]:
            shadow = (xx > (x0 + 0.015) * W) & (xx < (x1 + 0.015) * W) & (yy > (y0 + 0.02) * H) & (yy < (y1 + 0.02) * H)
            img[shadow] *= 0.62
            roof = (xx > x0 * W) & (xx < x1 * W) & (yy > y0 * H) & (yy < y1 * H)
            fill(roof, rgb, 0.03)
            ridge = roof & (np.abs(yy - 0.5 * (y0 + y1) * H) < max(0.6, H / 200))
            img[ridge] *= 0.85
        # Parking lot with parked cars: static, so never to be detected.
        lot = (xx > 0.05 * W) & (xx < 0.40 * W) & (yy > 0.70 * H) & (yy < 0.95 * H)
        fill(lot, (0.44, 0.44, 0.46), 0.02)
        for i in range(7):
            line = lot & (np.abs(xx - (0.07 + 0.05 * i) * W) < max(0.6, W / 400)) & (yy < 0.80 * H)
            img[line] = (0.85, 0.85, 0.8)
        for i, rgb in [(0, (0.7, 0.15, 0.12)), (2, (0.15, 0.25, 0.6)), (5, (0.85, 0.85, 0.85))]:
            car = (xx > (0.078 + 0.05 * i) * W) & (xx < (0.112 + 0.05 * i) * W) & (yy > 0.715 * H) & (yy < 0.79 * H)
            img[car] = rgb
        # Pond.
        pond = ((xx - 0.88 * W) / (0.09 * W)) ** 2 + ((yy - 0.84 * H) / (0.10 * H)) ** 2 < 1
        fill(pond, (0.16, 0.30, 0.42), 0.02)
        # Trees: canopies drawn last; their pixels sway in the clutter scenario.
        trees = []
        canopy = np.zeros((H, W), bool)
        for cx, cy, r in [(0.47, 0.75, 0.05), (0.55, 0.86, 0.06), (0.52, 0.31, 0.035), (0.33, 0.33, 0.04),
                          (0.95, 0.52, 0.04), (0.62, 0.95, 0.05)]:
            d = np.hypot(xx - cx * W, yy - cy * H) / (r * W)
            m = d < 1.0
            img[m] = (np.array([0.13, 0.28, 0.12], np.float32) * (1.15 - 0.45 * d[m, None]))
            canopy |= m
            trees.append((cx * W, cy * H, r * W))
        return np.clip(img, 0, 1), (canopy, trees), pond

    # ----------------------------------------------------------------- actors

    def _quota(self) -> dict[str, int]:
        return {"vehicle": 4, "person": 3, "drone": 1 if self.scenario == "crossing" else 0}

    def _spawn(self, initial: bool = False) -> None:
        rng, W, H = self.rng, self.w, self.h
        counts = {k: sum(a.label == k for a in self._actors) for k in self._quota()}
        short = [k for k, q in self._quota().items() if counts[k] < q]
        if not short:
            return
        kind = short[int(rng.integers(len(short)))]
        aid = self._next_id
        self._next_id += 1
        k = self.contrast
        if kind == "vehicle":
            li = int(rng.integers(len(self._lanes)))
            lane = self._lanes[li]
            speed = rng.uniform(0.10, 0.20) * W
            length, width = 0.085 * W, 0.045 * H
            color = tuple(np.clip(0.45 + k * (rng.choice([[0.5, 0.05, 0.0], [-0.3, -0.3, -0.3], [0.45, 0.45, 0.45],
                                                           [-0.2, 0.0, 0.4], [0.4, 0.35, -0.2]]) ), 0, 1))
            span = W if lane["axis"] == "x" else H
            pos = rng.uniform(0.1, 0.9) * span if initial else (-length if lane["dir"] > 0 else span + length)
            if lane["axis"] == "x":
                a = _Actor(aid, "vehicle", pos, lane["c"], lane["dir"] * speed, 0.0, length, width, color, li)
            else:
                a = _Actor(aid, "vehicle", lane["c"], pos, 0.0, lane["dir"] * speed, width, length, color, li)
            if any(o.lane == li and math.hypot(o.x - a.x, o.y - a.y) < 2.5 * length for o in self._actors):
                return
        elif kind == "person":
            horizontal = rng.random() < 0.5
            speed = rng.uniform(0.02, 0.04) * W * rng.choice([-1, 1])
            size = max(3.0, 0.014 * W)
            color = tuple(np.clip(np.array([0.2, 0.2, 0.25]) + k * rng.uniform(-0.15, 0.6, 3), 0, 1))
            if horizontal:
                y = rng.choice([0.375, 0.625]) * H
                x = rng.uniform(0.05, 0.95) * W if initial else (0.0 if speed > 0 else W)
                a = _Actor(aid, "person", x, y, speed, 0.0, size, size, color)
            else:
                x = rng.choice([0.625, 0.775]) * W
                y = rng.uniform(0.05, 0.95) * H if initial else (0.0 if speed > 0 else H)
                a = _Actor(aid, "person", x, y, 0.0, speed, size, size, color)
        else:
            size = max(3.0, 0.016 * W)
            a = _Actor(aid, "drone", 0.0, rng.uniform(0.1, 0.4) * H, 0.35 * W, 0.08 * H, size, size, (0.08, 0.08, 0.1))
        self._actors.append(a)

    def _step_actors(self, t: float, dt: float) -> None:
        red = self.scenario == "stop-and-go" and (t % 12.0) < 6.0
        for a in self._actors:
            a.speed = 1.0
            if a.lane >= 0:
                lane = self._lanes[a.lane]
                pos = a.x if lane["axis"] == "x" else a.y
                front = pos + lane["dir"] * (a.w if lane["axis"] == "x" else a.h) / 2
                to_stop = (lane["stop"] - front) * lane["dir"]
                if red and 0.0 <= to_stop < 0.06 * self.w:
                    a.speed = 0.0
                length = a.w if lane["axis"] == "x" else a.h
                cruise = math.hypot(a.vx, a.vy)
                for o in self._actors:   # car following: never faster than the car just ahead
                    if o is a or o.lane != a.lane:
                        continue
                    other = o.x if lane["axis"] == "x" else o.y
                    gap = (other - pos) * lane["dir"]
                    if 0 < gap < 1.6 * length:
                        lead = o.speed * math.hypot(o.vx, o.vy) / max(cruise, 1e-9)
                        a.speed = min(a.speed, 0.0 if gap < 1.25 * length else lead)
            a.x += a.vx * a.speed * dt
            a.y += a.vy * a.speed * dt
        margin = 0.1 * self.w
        self._actors = [a for a in self._actors
                        if -margin < a.x < self.w + margin and -margin < a.y < self.h + margin]
        self._spawn_clock -= dt
        if self._spawn_clock <= 0:
            self._spawn()
            self._spawn_clock = self.rng.uniform(0.3, 1.2)

    # ------------------------------------------------------------------ frames

    def _read(self):
        i = self._index
        if self.limit is not None and i >= self.limit:
            return None
        t, dt = i / self.fps, 1.0 / self.fps
        if i:
            self._step_actors(t, dt)
        img = self._bg.copy()
        H, W = self.h, self.w

        if self.scenario == "clutter":
            canopy, _ = self._trees
            sway = 0.10 * np.sin(0.35 * self._xx + 0.21 * self._yy + 7.0 * t) * np.sin(2.3 * t + 0.02 * self._xx)
            img[canopy] *= (1.0 + sway[canopy, None])
            shimmer = 0.06 * np.sin(0.9 * self._xx - 5.0 * t) * np.cos(0.7 * self._yy + 3.0 * t)
            img[self._pond] += shimmer[self._pond, None]
        if self.scenario == "lights":
            img *= 1.0 + 0.12 * math.sin(2 * math.pi * t / 15.0)
            if t >= 8.0:
                pool = np.exp(-(((self._xx - 0.45 * W) ** 2 + (self._yy - 0.55 * H) ** 2) / (2 * (0.12 * W) ** 2)))
                img += 0.35 * pool[..., None]

        objects, fg = [], np.zeros((H, W), bool)
        for a in self._actors:
            box = self._draw(img, a, fg)
            if box is not None:
                objects.append({"id": a.id, "label": a.label, "bbox": box, "moving": a.speed > 0.0})

        if self.scenario == "jitter":
            dy, dx = (int(v) for v in self.rng.integers(-2, 3, 2))
            img = np.roll(img, (dy, dx), axis=(0, 1))
            fg = np.roll(fg, (dy, dx), axis=(0, 1))
            for o in objects:
                x0, y0, x1, y1 = o["bbox"]
                o["bbox"] = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)

        img += self.noise * self.rng.standard_normal(img.shape, dtype=np.float32)
        out = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        return out, None, {"objects": objects, "fg_mask": fg}

    def _draw(self, img: np.ndarray, a: _Actor, fg: np.ndarray):
        H, W = self.h, self.w
        x0, x1 = int(round(a.x - a.w / 2)), int(round(a.x + a.w / 2))
        y0, y1 = int(round(a.y - a.h / 2)), int(round(a.y + a.h / 2))
        cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
        if cx1 - cx0 < 1 or cy1 - cy0 < 1:
            return None
        color = np.array(a.color, np.float32)
        if a.label == "vehicle":
            region = (slice(cy0, cy1), slice(cx0, cx1))
            img[region] = color
            fg[region] = True
            # Windscreen: a darker band towards the direction of travel (clipped, never wrapped).
            if abs(a.vx) > 0:
                wx = x1 - int(0.3 * a.w) if a.vx > 0 else x0 + int(0.15 * a.w)
                s0, s1 = np.clip([wx, wx + max(1, int(0.15 * a.w))], 0, W)
                img[cy0:cy1, s0:s1] *= 0.45
            else:
                wy = y1 - int(0.3 * a.h) if a.vy > 0 else y0 + int(0.15 * a.h)
                s0, s1 = np.clip([wy, wy + max(1, int(0.15 * a.h))], 0, H)
                img[s0:s1, cx0:cx1] *= 0.45
        else:
            yy = self._yy[cy0:cy1, cx0:cx1]
            xx = self._xx[cy0:cy1, cx0:cx1]
            m = ((xx + 0.5 - a.x) / (a.w / 2)) ** 2 + ((yy + 0.5 - a.y) / (a.h / 2)) ** 2 <= 1.0
            if a.label == "drone":
                m |= (np.abs(xx + 0.5 - a.x) < 0.6) | (np.abs(yy + 0.5 - a.y) < 0.6)
            if not m.any():
                return None
            img[cy0:cy1, cx0:cx1][m] = color
            fg[cy0:cy1, cx0:cx1] |= m
        return (float(cx0), float(cy0), float(cx1), float(cy1))


@SOURCES.register("synthetic.radar")
class SyntheticRadar(Source):
    """Range–Doppler maps: K-distributed sea clutter on a zero-Doppler ridge plus movers.

    Rows are range bins, columns Doppler bins (zero Doppler in the middle).
    Targets drift in range at a rate consistent with their Doppler bin.
    """

    def __init__(self, range_bins: int = 160, doppler_bins: int = 96, fps: float = 10.0,
                 frames: int | None = None, targets: int = 4, snr_db: float = 22.0, seed: int = 11) -> None:
        super().__init__()
        self.R, self.D, self.fps, self.limit = int(range_bins), int(doppler_bins), float(fps), frames
        self.rng = np.random.default_rng(seed)
        self.info = SourceInfo("synthetic.radar", "radar", self.fps, frames)
        rr = np.arange(self.R, dtype=np.float32)[:, None]
        dd = np.arange(self.D, dtype=np.float32)[None, :] - self.D / 2
        ridge = np.exp(-0.5 * (dd / 1.6) ** 2) + 0.02 * np.exp(-0.5 * (dd / 6.0) ** 2)
        range_profile = 3e3 * (1.0 + rr / 20.0) ** -2.5
        # K-distribution = complex Gaussian speckle × Gamma texture (shape ν = 1.5), slowly evolving.
        self._texture = self.rng.gamma(1.5, 1 / 1.5, (self.R, 1)).astype(np.float32)
        self._clutter_power = (range_profile * ridge).astype(np.float32)
        self._snr = 10 ** (snr_db / 10.0)
        self._targets = [self._new_target() for _ in range(int(targets))]
        self._next = len(self._targets) + 1

    def _new_target(self, tid: int | None = None) -> dict:
        rng = self.rng
        side = rng.choice([-1, 1])
        dop = side * rng.uniform(6, self.D / 2 - 4)
        return {"id": tid or int(rng.integers(1, 1 << 30)), "r": rng.uniform(15, self.R - 15), "d": dop,
                "rate": -dop * 0.12, "amp": math.sqrt(self._snr * rng.uniform(0.7, 1.6))}

    def _read(self):
        i = self._index
        if self.limit is not None and i >= self.limit:
            return None
        rng, dt = self.rng, 1.0 / self.fps
        # Texture decorrelates over ~5 s; speckle is fresh every frame.
        self._texture = 0.98 * self._texture + 0.02 * rng.gamma(1.5, 1 / 1.5, self._texture.shape).astype(np.float32)
        power = self._clutter_power * self._texture + 1.0
        shape = (self.R, self.D)
        x = (rng.standard_normal(shape, dtype=np.float32) + 1j * rng.standard_normal(shape, dtype=np.float32))
        x *= np.sqrt(power / 2.0)
        objects = []
        for k, tg in enumerate(self._targets):
            if i:
                tg["r"] += tg["rate"] * dt
            if not 2 <= tg["r"] < self.R - 2:
                self._targets[k] = tg = self._new_target(self._next)
                self._next += 1
            r0, d0 = int(tg["r"]), int(tg["d"] + self.D / 2)
            phase = np.exp(1j * rng.uniform(0, 2 * np.pi))
            x[r0:r0 + 2, d0:d0 + 2] += tg["amp"] * phase * np.array([[1.0, 0.6], [0.6, 0.35]])
            objects.append({"id": tg["id"], "label": "target", "bbox": (d0 - 1.0, r0 - 1.0, d0 + 3.0, r0 + 3.0),
                            "moving": True})
        return x.astype(np.complex64), None, {"objects": objects}


@SOURCES.register("synthetic.lidar")
class SyntheticLidar(Source):
    """Point clouds of a car park: walls, poles and parked cars (static), movers, ground and dust."""

    def __init__(self, fps: float = 10.0, frames: int | None = None, extent_m: float = 25.0,
                 cell_m: float = 0.25, seed: int = 5) -> None:
        super().__init__()
        self.fps, self.limit, self.extent, self.cell = float(fps), frames, float(extent_m), float(cell_m)
        self.rng = np.random.default_rng(seed)
        self.info = SourceInfo("synthetic.lidar", "lidar", self.fps, frames,
                               extra={"extent_m": extent_m, "cell_m": cell_m})
        self._static = [  # (x0, y0, x1, y1, height) footprints in metres
            (-22, 12, -6, 20, 6.0), (4, 14, 20, 22, 8.0), (-20, -22, -16, -6, 3.0),
            (-9, -8, -4.5, -6.2, 1.5), (-9, -4, -4.5, -2.2, 1.5), (10, -12, 14.5, -10.2, 1.5),
        ] + [(px - 0.2, py - 0.2, px + 0.2, py + 0.2, 4.0) for px, py in [(-12, 2), (0, 8), (12, 2), (18, -18)]]
        self._movers = [self._new_mover(k, initial=True) for k in range(5)]
        self._next = 6

    def _new_mover(self, mid: int, initial: bool = False) -> dict:
        rng = self.rng
        car = rng.random() < 0.5
        size = (4.4, 1.8, 1.5) if car else (0.6, 0.6, 1.7)
        speed = rng.uniform(4, 9) if car else rng.uniform(0.8, 1.6)
        heading = rng.choice([0.0, np.pi, np.pi / 2, -np.pi / 2])
        lateral = rng.uniform(-10, 10)
        start = rng.uniform(-20, 20) if initial else -24.0
        x, y = (start, lateral) if heading in (0.0, np.pi) else (lateral, start)
        if heading == np.pi:
            x = -x
        if heading == -np.pi / 2:
            y = -y
        return {"id": mid, "label": "vehicle" if car else "person", "x": x, "y": y,
                "vx": speed * math.cos(heading), "vy": speed * math.sin(heading), "size": size}

    def _box_points(self, x0, y0, x1, y1, height, n):
        rng = self.rng
        t = rng.random(n)
        side = rng.integers(0, 4, n)
        px = np.where(side == 0, x0 + t * (x1 - x0), np.where(side == 1, x1, np.where(side == 2, x1 - t * (x1 - x0), x0)))
        py = np.where(side == 0, y0, np.where(side == 1, y0 + t * (y1 - y0), np.where(side == 2, y1, y1 - t * (y1 - y0))))
        pz = rng.uniform(0.05, height, n)
        return np.column_stack([px, py, pz])

    def _read(self):
        i = self._index
        if self.limit is not None and i >= self.limit:
            return None
        rng, dt = self.rng, 1.0 / self.fps
        parts = []
        for x0, y0, x1, y1, hgt in self._static:
            perim = 2 * ((x1 - x0) + (y1 - y0))
            parts.append(self._box_points(x0, y0, x1, y1, hgt, int(rng.poisson(30 * perim))))
        objects = []
        for k, m in enumerate(self._movers):
            if i:
                m["x"] += m["vx"] * dt
                m["y"] += m["vy"] * dt
            if max(abs(m["x"]), abs(m["y"])) > self.extent - 0.5:
                self._movers[k] = m = self._new_mover(self._next)
                self._next += 1
            L, Wd, Hh = m["size"]
            horizontal = abs(m["vx"]) > abs(m["vy"])
            hx, hy = (L / 2, Wd / 2) if horizontal else (Wd / 2, L / 2)
            parts.append(self._box_points(m["x"] - hx, m["y"] - hy, m["x"] + hx, m["y"] + hy, Hh,
                                          int(rng.poisson(60 * 2 * (hx + hy)))))
            gx0, gy0 = (m["x"] - hx + self.extent) / self.cell, (self.extent - (m["y"] + hy)) / self.cell
            objects.append({"id": m["id"], "label": m["label"], "moving": True,
                            "bbox": (gx0, gy0, gx0 + 2 * hx / self.cell, gy0 + 2 * hy / self.cell),
                            "position_m": (m["x"], m["y"])})
        ground = np.column_stack([rng.uniform(-self.extent, self.extent, (6000, 2)), rng.normal(0, 0.04, 6000)])
        dust = np.column_stack([rng.uniform(-self.extent, self.extent, (150, 2)), rng.uniform(0.3, 2.5, 150)])
        pts = np.vstack(parts + [ground, dust]).astype(np.float32)
        pts += rng.normal(0, 0.02, pts.shape).astype(np.float32)
        return pts, None, {"objects": objects}
