"""CDnet 2014 evaluation, exactly as the benchmark's own code computes it.

The reference is ``processVideoFolder.m`` / ``Stats.m`` of the official
MATLAB utilities (changedetection.net, "MatlabCode2014"). Their rules are
easy to get subtly wrong, so they are reproduced here literally:

* Only frames inside ``temporalROI.txt`` (inclusive) are scored; the frames
  before it are the method's free warm-up.
* Ground-truth labels: 0 static, 50 hard shadow, 85 outside the spatial ROI,
  170 unknown (motion blur at object borders), 255 motion. Positives are
  ``gt == 255``; negatives are ``gt <= 50`` — shadows count as background;
  85 and 170 are ignored. No ``ROI.bmp`` masking is applied: the 85 label
  already carries it.
* An output pixel counts only if it is exactly 0 or 255; any other grey
  level is ignored on both sides of the confusion matrix. Boolean masks (or
  0/1 uint8) are mapped to 0/255 first, as the official code does.
* Per-video metrics come from the video's summed confusion matrix; a
  category's metric is the **mean over its videos**; the overall metric is
  the mean over categories.

``validate_against_matlab`` in ``experiments/`` checks this module against
the official code on real outputs; the tests check the rules on toy arrays.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

STATIC, SHADOW, OUTSIDE_ROI, UNKNOWN, MOTION = 0, 50, 85, 170, 255
METRICS = ("recall", "specificity", "fpr", "fnr", "pwc", "precision", "fmeasure")
CATEGORIES = ("baseline", "dynamicBackground", "cameraJitter", "intermittentObjectMotion", "shadow", "thermal",
              "badWeather", "lowFramerate", "nightVideos", "PTZ", "turbulence")


@dataclass(frozen=True, slots=True)
class Video:
    category: str
    name: str
    path: str
    first: int          # temporal ROI, inclusive, 1-based frame numbers as in the file names
    last: int

    def input_file(self, index: int) -> str:
        return os.path.join(self.path, "input", f"in{index:06d}.jpg")

    def gt_file(self, index: int) -> str:
        return os.path.join(self.path, "groundtruth", f"gt{index:06d}.png")


def read_temporal_roi(video_dir: str) -> tuple[int, int]:
    with open(os.path.join(video_dir, "temporalROI.txt")) as fh:
        first, last = (int(v) for v in fh.read().split()[:2])
    return first, last


def list_videos(dataset_root: str, categories: tuple[str, ...] | list[str] | None = None) -> list[Video]:
    """Video folders that hold ``input/``, ``groundtruth/``, ``ROI.bmp`` and ``temporalROI.txt``."""
    out = []
    for cat in categories or CATEGORIES:
        cdir = os.path.join(dataset_root, cat)
        if not os.path.isdir(cdir):
            continue
        for name in sorted(os.listdir(cdir)):
            vdir = os.path.join(cdir, name)
            needed = ("input", "groundtruth", "ROI.bmp", "temporalROI.txt")
            if all(os.path.exists(os.path.join(vdir, n)) for n in needed):
                out.append(Video(cat, name, vdir, *read_temporal_roi(vdir)))
    return out


def as_binary(mask: np.ndarray) -> np.ndarray:
    """Official conversion: logical or 0/1 uint8 → 0/255; RGB → grey; other values kept (and ignored later)."""
    m = np.asarray(mask)
    if m.ndim == 3:
        m = np.round(m[..., :3] @ np.array([0.2989, 0.5870, 0.1140])).astype(np.uint8)
    if m.dtype == bool or (m.dtype == np.uint8 and m.size and m.min() == 0 and m.max() == 1):
        return m.astype(np.uint8) * 255
    return m.astype(np.uint8)


def confusion(binary: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """``[TP, FP, FN, TN, SE]`` for one frame (SE: shadow pixels marked as motion)."""
    b = as_binary(binary)
    g = np.asarray(gt)
    if g.ndim == 3:
        g = g[..., 0]
    if b.shape != g.shape:
        raise ValueError(f"mask {b.shape} and ground truth {g.shape} differ in size")
    pos, neg = g == MOTION, g <= SHADOW
    on, off = b == 255, b == 0
    return np.array([np.count_nonzero(pos & on), np.count_nonzero(neg & on), np.count_nonzero(pos & off),
                     np.count_nonzero(neg & off), np.count_nonzero((g == SHADOW) & on)], dtype=np.int64)


def metrics(cm: np.ndarray) -> dict[str, float]:
    """The seven CDnet metrics from a summed confusion matrix (NaN where MATLAB gives 0/0)."""
    tp, fp, fn, tn, _ = (float(v) for v in cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.float64(tp) / (tp + fn)
        precision = np.float64(tp) / (tp + fp)
        out = {"recall": recall, "specificity": np.float64(tn) / (tn + fp), "fpr": np.float64(fp) / (fp + tn),
               "fnr": np.float64(fn) / (tp + fn), "pwc": 100.0 * np.float64(fn + fp) / (tp + fp + fn + tn),
               "precision": precision, "fmeasure": 2.0 * (recall * precision) / (recall + precision)}
    return {k: float(v) for k, v in out.items()}


def evaluate_video(video: Video, binary_dir: str, read=None) -> np.ndarray:
    """Sum the confusion matrix over the temporal ROI; masks are ``bin%06d.png`` in ``binary_dir``."""
    read = read or _read_png
    cm = np.zeros(5, np.int64)
    for i in range(video.first, video.last + 1):
        cm += confusion(read(os.path.join(binary_dir, f"bin{i:06d}.png")), read(video.gt_file(i)))
    return cm


def summarise(cms: dict[tuple[str, str], np.ndarray]) -> dict:
    """Per-video metrics, per-category means and the overall mean of category means."""
    videos = {k: metrics(cm) for k, cm in cms.items()}
    cats: dict[str, list[dict[str, float]]] = {}
    for (cat, _), m in videos.items():
        cats.setdefault(cat, []).append(m)
    category = {c: {k: float(np.mean([m[k] for m in ms])) for k in METRICS} for c, ms in cats.items()}
    overall = {k: float(np.mean([m[k] for m in category.values()])) for k in METRICS} if category else {}
    return {"videos": videos, "categories": category, "overall": overall}


AGE_BINS_S = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0, float("inf"))


def age_profile(video: Video, binary_dir: str, fps: float = 30.0, bins_s: tuple[float, ...] = AGE_BINS_S,
                read=None) -> dict[str, np.ndarray]:
    """Recall by *foreground age* and false-positive rate by *time since departure*.

    No object annotations are needed. A ground-truth motion pixel's age is the
    number of consecutive frames it has carried the motion label; a pixel on a
    moving object is young, a pixel on a stopped object grows old. Recall
    binned by age is the retention curve R(Δ): absorption shows as recall
    falling with age. Symmetrically, a static pixel's time since it last
    carried the motion label measures ghosts: false positives shortly after
    an object left. Ages run from the first frame of the video; only frames
    in the temporal ROI are scored, with the official label rules.
    """
    read = read or _read_png
    edges = np.asarray(bins_s, float) * fps
    nb = len(edges) - 1
    tp, fn, fp, tn = (np.zeros(nb, np.int64) for _ in range(4))
    age = since = None
    for i in range(1, video.last + 1):
        g = np.asarray(read(video.gt_file(i)))
        g = g[..., 0] if g.ndim == 3 else g
        if age is None:
            age = np.zeros(g.shape, np.int64)
            since = np.full(g.shape, -1, np.int64)        # -1: never carried the motion label
        motion = g == MOTION
        age = np.where(motion, age + 1, 0)
        since = np.where(motion, 0, np.where(since >= 0, since + 1, -1))
        if i < video.first:
            continue
        b = as_binary(read(os.path.join(binary_dir, f"bin{i:06d}.png")))
        on, off = b == 255, b == 0
        ka = np.clip(np.searchsorted(edges, age[motion], side="right") - 1, 0, nb - 1)
        tp += np.bincount(ka[on[motion]], minlength=nb)
        fn += np.bincount(ka[off[motion]], minlength=nb)
        neg = (g <= SHADOW) & (since > 0)
        ks = np.clip(np.searchsorted(edges, since[neg], side="right") - 1, 0, nb - 1)
        fp += np.bincount(ks[on[neg]], minlength=nb)
        tn += np.bincount(ks[off[neg]], minlength=nb)
    return {"edges_s": np.asarray(bins_s), "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def upsample_mask(grid_mask: np.ndarray, factor: int, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour map from the work grid back to sensor pixels.

    The work grid covers the top-left ``(h // f)·f × (w // f)·f`` pixels; the
    uncovered right/bottom border (< f pixels) is filled from the nearest
    grid row or column so every scored pixel gets a decision.
    """
    up = np.repeat(np.repeat(np.asarray(grid_mask, bool), factor, axis=0), factor, axis=1)
    h, w = shape
    out = np.zeros((h, w), bool)
    hh, ww = min(h, up.shape[0]), min(w, up.shape[1])
    out[:hh, :ww] = up[:hh, :ww]
    if hh < h:
        out[hh:, :ww] = up[hh - 1:hh, :ww]
    if ww < w:
        out[:, ww:] = out[:, ww - 1:ww]
    return out


def write_mask(path: str, mask: np.ndarray) -> None:
    from PIL import Image  # optional dependency, needed only to write results
    Image.fromarray(np.where(np.asarray(mask, bool), 255, 0).astype(np.uint8)).save(path)


def _read_png(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im)
