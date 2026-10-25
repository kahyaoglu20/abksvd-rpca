"""The separation stage: a two-timescale background model on a work grid.

* **Work grid.** Frames are box-filtered down so that at most
  ``max_pixels`` cells remain (times the governor's ``grid_scale``). This is
  the single largest efficiency lever on an edge board: the cost of every
  later step scales with it, and targets of a few pixels survive a 2–4×
  reduction. Changing resolution at run time re-expresses the learned
  subspace on the new grid instead of forgetting it.

* **Fast timescale** (every frame): robust projection onto the background
  subspace and an incremental-SVD update — see :mod:`abksvd.core.subspace`.
  The update is *foreground-aware*: outliers (plus a one-cell halo) and
  pixels under confirmed tracks are imputed from the background fit, so
  moving targets leave no trails and a car that stops at a light stays a car.

* **Slow timescale**: PCP over a short, temporally spaced window bootstraps
  the subspace and, optionally, re-anchors it from a buffer of cleaned
  frames. This is where the batch solver and its Gram/Krylov SVD backends
  earn their place.

* **Self-repair.** Three mechanisms keep a stale model from lying:
  a scene-change detector re-bootstraps when most of the view changes;
  pixels that stay outliers for ``release_frames`` without track support are
  learned again (a parked car is eventually background); and blobs whose
  edges exist in the *model* but not in the *frame* are recognised as ghosts
  (an object that was in the background has left) and healed at once.

* **Stabilisation** (optional): sub-pixel translation estimated by phase
  correlation against the current background removes vibration jitter.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core import RobustSubspace, pcp, robust_sigma
from ..detect.components import dilate
from ..imaging import align_to, block_mean, resize_bilinear
from ..types import BBox, Detection


@dataclass(slots=True)
class BackgroundConfig:
    max_pixels: int | None = None      # work-grid budget at grid_scale 1; None: device profile's
    rank_max: int = 6
    rank_min: int = 1
    forgetting: float = 0.97           # energy forgetting factor; memory ≈ 1/(1−f) frames
    kappa: float = 2.5                 # cleaning threshold, in noise σ
    inner_iters: int = 2
    prox: str = "soft"
    bootstrap_frames: int = 16
    bootstrap_stride: int = 5          # keep every n-th frame: spreads the window over time
    reanchor_every: int = 0            # frames between PCP re-anchors; 0 disables
    reanchor_window: int = 16          # cleaned frames kept for re-anchoring
    release_frames: int = 90           # unprotected outliers older than this are learned
    ghost_ratio: float = 1.8           # model-edge / frame-edge energy above which a blob is a ghost
    max_object_fraction: float = 0.08  # blobs larger than this share of the view are scene changes
    noise_memory: int = 150            # frames of memory of the per-pixel residual variance map
    stabilize: bool = False
    max_shift: float = 3.0             # work-grid pixels
    scene_change_fraction: float = 0.3
    scene_change_frames: int = 3
    protect_margin: float = 0.2        # box growth (fraction of size) when protecting tracks
    protect_still_s: float = 15.0      # stop protecting unverified tracks standing still this long
    protect_requires_motion: bool = True  # unverified tracks must have travelled to earn protection

    def validate(self) -> None:
        if self.max_pixels is not None and self.max_pixels < 64:
            raise ValueError("background.max_pixels must be >= 64")
        if self.bootstrap_frames < 3 or self.bootstrap_stride < 1:
            raise ValueError("background.bootstrap_frames must be >= 3 and bootstrap_stride >= 1")
        if not 0.0 < self.scene_change_fraction <= 1.0:
            raise ValueError("background.scene_change_fraction must lie in (0, 1]")
        if not 0.0 < self.forgetting < 1.0:
            raise ValueError("background.forgetting must lie in (0, 1)")


@dataclass(slots=True)
class BackgroundStep:
    grid: tuple[int, int]
    factor: int                        # full-resolution pixels per grid cell
    signal: np.ndarray                 # aligned work-grid input
    background: np.ndarray
    residual: np.ndarray
    sigma: float                       # global robust noise scale
    scale: np.ndarray | float          # per-pixel noise scale used for detection (>= sigma)
    phase: str                         # bootstrap | tracking
    shift: tuple[float, float] = (0.0, 0.0)  # camera displacement removed, grid pixels (dy, dx)
    invalid: np.ndarray | None = None  # grid cells without valid data this frame
    events: list[tuple[str, str]] = field(default_factory=list)


class BackgroundModel:
    def __init__(self, config: BackgroundConfig | None = None, noise_floor: float = 0.0) -> None:
        self.config = config or BackgroundConfig()
        self.config.validate()
        self.noise_floor = float(noise_floor)   # the modality's physical floor on the residual scale
        self.grid_scale = 1
        self._shape_full: tuple[int, int] | None = None
        self._factor = 1
        self._grid: tuple[int, int] = (0, 0)
        self._subspace: RobustSubspace | None = None
        self._boot: list[np.ndarray] = []
        self._boot_seen = 0
        self._clean: deque[np.ndarray] = deque(maxlen=self.config.reanchor_window)
        self._since_anchor = 0
        self._change_run = 0
        self._age: np.ndarray | None = None
        self._var: np.ndarray | None = None
        self._last: BackgroundStep | None = None

    # ------------------------------------------------------------- geometry

    @property
    def factor(self) -> int:
        return self._factor

    @property
    def grid(self) -> tuple[int, int]:
        return self._grid

    @property
    def subspace(self) -> RobustSubspace | None:
        return self._subspace

    def _plan_grid(self, shape: tuple[int, int]) -> tuple[int, tuple[int, int]]:
        h, w = shape
        base = max(1, math.ceil(math.sqrt(h * w / (self.config.max_pixels or 20_000))))
        f = base * max(1, int(self.grid_scale))
        return f, (h // f, w // f)

    def set_grid_scale(self, scale: int) -> None:
        """Change resolution (governor); the learned model is resampled, not discarded."""
        self.grid_scale = max(1, int(scale))
        if self._shape_full is not None:
            self._apply_grid(*self._plan_grid(self._shape_full))

    def _apply_grid(self, factor: int, grid: tuple[int, int]) -> None:
        if (factor, grid) == (self._factor, self._grid):
            return
        old = self._grid
        self._factor, self._grid = factor, grid
        self._boot.clear()
        self._clean.clear()
        self._age = np.zeros(grid, np.int32)
        self._var = None
        self._last = None
        if self._subspace is None or not self._subspace.ready or old == (0, 0):
            self._subspace = None
            return
        U = self._subspace.U
        mapped = np.column_stack([resize_bilinear(U[:, j].reshape(old), grid).reshape(-1)
                                  for j in range(U.shape[1])])
        self._subspace.remap(mapped)

    # ------------------------------------------------------------- per frame

    def step(self, signal: np.ndarray, protect: list[BBox] | None = None, learn: bool = True,
             foreground_fraction: float | None = None, movers: list[BBox] | None = None) -> BackgroundStep:
        """Separate one full-resolution signal image.

        ``protect``: boxes whose pixels must not be learned (confirmed tracks).
        ``movers``: boxes of moving targets, excluded from the noise map so busy
        roads keep their sensitivity. ``foreground_fraction`` is the detector's
        verdict on the *previous* frame; it drives scene-change detection.
        """
        cfg = self.config
        shape = signal.shape[:2]
        if shape != self._shape_full:
            self._shape_full = shape
            self._apply_grid(*self._plan_grid(shape))
        x = block_mean(signal, self._factor)
        events: list[tuple[str, str]] = []

        if foreground_fraction is not None and self._subspace is not None:
            self._change_run = self._change_run + 1 if foreground_fraction > cfg.scene_change_fraction else 0
            if self._change_run >= cfg.scene_change_frames:
                self.reset()
                events.append(("scene_change", f"{foreground_fraction:.0%} of the view changed; re-learning background"))

        shift, invalid = (0.0, 0.0), None
        if cfg.stabilize:
            # Align to the learned background; while bootstrapping, to the first kept
            # frame, so the background itself is learned from aligned frames.
            if self._subspace is not None and self._last is not None:
                ref = self._last.background
            elif self._boot:
                ref = self._boot[0].reshape(self._grid)
            else:
                ref = None
            if ref is not None:
                x, bad, shift, _ = align_to(ref, np.asarray(signal, np.float32), self._factor, cfg.max_shift)
                if bad.any():
                    invalid = bad
                    x[invalid] = ref[invalid]

        if self._subspace is None:
            self._last = self._bootstrap(x, shift, invalid, events)
            return self._last

        mask = self._protect_mask(protect)
        if invalid is not None:
            mask = invalid if mask is None else (mask | invalid)
        vec = x.reshape(-1)
        proj = self._subspace.project(vec, None if mask is None else mask.reshape(-1))
        resid = proj.residual.reshape(self._grid)
        if invalid is not None:
            resid[invalid] = 0.0                     # no data there: no evidence either
        scale = self._noise_map(resid, proj.sigma, self._protect_mask(movers), learn)
        if learn:
            self._learn(vec, proj, resid, mask)
            self._maybe_reanchor(events)
        self._last = BackgroundStep(self._grid, self._factor, x, proj.background.reshape(self._grid), resid,
                                    proj.sigma, scale, "tracking", shift, invalid, events)
        return self._last

    @property
    def dynamic_fraction(self) -> float:
        """Share of the view whose residual fluctuates well above sensor noise (trees, water, glare)."""
        st = self._last
        if st is None or not isinstance(st.scale, np.ndarray):
            return 0.0
        return float(np.mean(st.scale > 2.0 * st.sigma))

    def screen(self, detections: list[Detection]) -> tuple[list[Detection], list[Detection]]:
        """Split blobs into objects and *model errors*, and heal the model errors at once.

        Three kinds of blob are not objects:

        * **Ghosts** — an object that was part of the background has left. The
          step across the blob's outline exists in the model ``b`` but not in
          the frame ``x``; for a real object, moving or stopped, it is the
          other way round, and dynamic textures have it in both.
        * **Illumination** — a light switched on, a cloud shadow. The frame keeps
          the model's structure, only brighter or darker (normalised
          cross-correlation of ``x`` and ``b`` near 1 on textured ground), or the
          residual is a smooth bump with no object boundary in it.
        * **Scene changes** — blobs larger than ``max_object_fraction`` of the view.

        Each is released for learning immediately instead of becoming a track.
        """
        st = self._last
        if st is None or st.phase != "tracking" or not detections:
            return detections, []
        f, (gh, gw) = self._factor, self._grid
        view = float(gh * gw * f * f)
        real, errors = [], []
        for det in detections:
            x0, y0, x1, y1 = det.bbox
            c0, c1 = max(int(x0 / f) - 1, 0), min(int(math.ceil(x1 / f)) + 1, gw)
            r0, r1 = max(int(y0 / f) - 1, 0), min(int(math.ceil(y1 / f)) + 1, gh)
            error = det.area > self.config.max_object_fraction * view
            if not error and c1 - c0 >= 3 and r1 - r0 >= 3:
                b = st.background[r0:r1, c0:c1]
                x = st.signal[r0:r1, c0:c1]
                e = st.residual[r0:r1, c0:c1]
                step_model, step_frame = _outline_step(b), _outline_step(x)
                error = (step_model > self.config.ghost_ratio * max(step_frame, 3.0 * st.sigma)
                         or _is_illumination(x, b, e, st.sigma))
            if error:
                errors.append(det)
                if self._age is not None:      # learn this region from the next frame on
                    self._age[r0:r1, c0:c1] = self.config.release_frames + 1
            else:
                real.append(det)
        return real, errors

    def reset(self) -> None:
        self._subspace = None
        self._var = None
        self._boot.clear()
        self._boot_seen = 0
        self._clean.clear()
        self._change_run = 0
        self._last = None
        if self._age is not None:
            self._age[:] = 0

    # ------------------------------------------------------------- internals

    def _noise_map(self, resid: np.ndarray, sigma: float, movers: np.ndarray | None, learn: bool
                   ) -> np.ndarray:
        """Per-pixel residual scale: sensor noise everywhere, more where the background flickers.

        An exponential average of the clipped squared residual. Pixels under
        moving targets are not updated, so traffic does not desensitise a road;
        stationary flicker (leaves, water, glare) raises its own threshold.
        Clipping at 8 sigma bounds how fast any single event can inflate the map.
        """
        floor = sigma * sigma
        e2 = np.minimum(resid.astype(np.float32) ** 2, 64.0 * floor)
        if self._var is None or self._var.shape != resid.shape:
            self._var = np.full(resid.shape, floor, np.float32)
        self._var = np.minimum(self._var, 64.0 * floor)
        if learn:
            a = 1.0 / max(1, self.config.noise_memory)
            upd = self._var + a * (e2 - self._var)
            self._var = upd if movers is None else np.where(movers, self._var, upd)
        return np.sqrt(np.maximum(self._var, floor))

    def _learn(self, vec: np.ndarray, proj, resid: np.ndarray, protect: np.ndarray | None) -> None:
        cfg = self.config
        outlier = np.abs(resid) > cfg.kappa * proj.sigma
        free = outlier if protect is None else (outlier & ~protect)
        self._age = np.where(free, self._age + 1, 0).astype(np.int32)
        stale = self._age > cfg.release_frames
        # Foreground-aware update: outliers and their halo are imputed from the fit,
        # except stale ones without track support, which the model must absorb.
        imputed = dilate(outlier, 1) & ~stale
        if protect is not None:
            imputed |= protect
        flat = imputed.reshape(-1)
        self._subspace.update(vec, proj, flat, raw=stale.reshape(-1) if stale.any() else None)
        self._remember_clean(vec, proj, flat)

    def _bootstrap(self, x: np.ndarray, shift, invalid, events) -> BackgroundStep:
        """Collect spaced frames; meanwhile the per-pixel median is the provisional background."""
        cfg = self.config
        if self._boot_seen % cfg.bootstrap_stride == 0 or not self._boot:
            self._boot.append(x.reshape(-1).copy())
        self._boot_seen += 1
        stack = np.stack(self._boot)
        bg = np.median(stack, axis=0) if len(self._boot) >= 3 else stack.mean(axis=0)
        resid = x.reshape(-1) - bg
        sigma = max(robust_sigma(resid, 4), self.noise_floor) if len(self._boot) >= 3 else float("inf")
        if len(self._boot) >= cfg.bootstrap_frames:
            M = np.column_stack(self._boot)
            res = pcp(M, rank_hint=cfg.rank_max, max_iter=60)
            noise = max(robust_sigma(M - res.L, 4), self.noise_floor)
            # Seed the noise map from the window: per-pixel MAD of the residual, so
            # flickering regions (foliage, water) are known from the first tracked frame.
            R = (M - res.L).reshape(*self._grid, -1)
            mad = 1.4826 * np.median(np.abs(R - np.median(R, axis=2, keepdims=True)), axis=2)
            self._var = np.maximum(mad, noise).astype(np.float32) ** 2
            sub = RobustSubspace(M.shape[0], rank_max=cfg.rank_max, rank_min=cfg.rank_min,
                                 forgetting=cfg.forgetting, kappa=cfg.kappa, inner_iters=cfg.inner_iters,
                                 prox=cfg.prox, sigma_floor=self.noise_floor)
            scale = math.sqrt(sub.n_eff / M.shape[1])     # window of B frames → model memory
            if res.rank == 0:                            # blank scene: the median is the model
                q = float(np.linalg.norm(bg))
                sub.seed((bg / max(q, 1e-12)).reshape(-1, 1), np.array([q * math.sqrt(sub.n_eff)]), noise)
            else:
                sub.seed(res.U, res.s * scale, noise)
            self._subspace = sub
            self._boot.clear()
            self._boot_seen = 0
            self._since_anchor = 0
            events.append(("background_ready", f"PCP bootstrap: rank {res.rank}, {res.iterations} iterations, "
                                               f"{res.elapsed_s * 1e3:.0f} ms"))
        return BackgroundStep(self._grid, self._factor, x, bg.reshape(self._grid).astype(np.float32),
                              resid.reshape(self._grid).astype(np.float32), sigma, sigma, "bootstrap", shift,
                              invalid, events)

    def _protect_mask(self, boxes: list[BBox] | None) -> np.ndarray | None:
        if not boxes:
            return None
        gh, gw = self._grid
        f, m = self._factor, self.config.protect_margin
        mask = np.zeros((gh, gw), bool)
        for x0, y0, x1, y1 in boxes:
            px, py = m * (x1 - x0), m * (y1 - y0)
            c0, c1 = int(max((x0 - px) / f, 0)), int(min(math.ceil((x1 + px) / f), gw))
            r0, r1 = int(max((y0 - py) / f, 0)), int(min(math.ceil((y1 + py) / f), gh))
            if c1 > c0 and r1 > r0:
                mask[r0:r1, c0:c1] = True
        return mask if mask.any() else None

    def _remember_clean(self, vec: np.ndarray, proj, imputed: np.ndarray) -> None:
        cfg = self.config
        if not cfg.reanchor_every:
            return
        stride = max(1, cfg.reanchor_every // max(1, cfg.reanchor_window))
        if self._subspace.updates % stride:
            return
        c = (vec - proj.sparse).astype(np.float32)
        c[imputed] = proj.background[imputed]
        self._clean.append(c)

    def _maybe_reanchor(self, events) -> None:
        cfg = self.config
        if not cfg.reanchor_every:
            return
        self._since_anchor += 1
        if self._since_anchor < cfg.reanchor_every or len(self._clean) < max(4, cfg.reanchor_window // 2):
            return
        self._since_anchor = 0
        res = pcp(np.column_stack(self._clean), rank_hint=cfg.rank_max, max_iter=40)
        if res.rank:
            self._subspace.seed(res.U, res.s * math.sqrt(self._subspace.n_eff / len(self._clean)))
            events.append(("reanchor", f"PCP re-anchor: rank {res.rank} in {res.elapsed_s * 1e3:.0f} ms"))


def _edge_energy(patch: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(patch, axis=0))) + np.mean(np.abs(np.diff(patch, axis=1))))


def _outline_step(patch: np.ndarray) -> float:
    """Contrast across a box outline: median just inside minus median just outside.

    ``patch`` is the box padded by one cell on every side, so its outer ring
    lies outside the box and the next ring lies just inside it. Medians make
    the measure indifferent to background texture.
    """
    if min(patch.shape) < 4:
        return 0.0
    outer = np.concatenate([patch[0], patch[-1], patch[1:-1, 0], patch[1:-1, -1]])
    p = patch[1:-1, 1:-1]
    inner = np.concatenate([p[0], p[-1], p[1:-1, 0], p[1:-1, -1]])
    return float(abs(np.median(inner) - np.median(outer)))


def _is_illumination(x: np.ndarray, b: np.ndarray, e: np.ndarray, sigma: float) -> bool:
    """Does the residual look like a change of light rather than an object?"""
    bz, xz = b - b.mean(), x - x.mean()
    if float(bz.std()) > 4.0 * sigma:                    # textured ground: structure preserved?
        ncc = float(np.sum(bz * xz) / max(np.sqrt(np.sum(bz * bz) * np.sum(xz * xz)), 1e-12))
        if ncc > 0.9:
            return True
    if e.size >= 48:                                     # large, smooth bump without a boundary
        amp = float(np.mean(np.abs(e)))
        return amp > 4.0 * sigma and _edge_energy(e) < 0.12 * amp
    return False
