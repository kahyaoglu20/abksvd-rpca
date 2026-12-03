"""J11 (release 2.0.0): post-freeze CDnet runs declared in paper/steps/J11_v2_review_response.md.

Front end frozen (configs/paper.toml); verifier settings configs/paper_verifier.toml. Nothing
here changes the frozen method V2; every variant except V2log is a post-freeze variant.

  V2log   the frozen V2, rerun with every verifier look and the lock-in split logged (P10, §3.3);
          its IOM masks must equal the archived j4_V2 masks
  V5      V2 + track.revoke_after = 2: re-verifying policy (§3.4); looks logged as for V2log
  DONLY   detector-only protection (§3.7): the detector on the full frame every 9 frames, its
          boxes protected until the next sweep; no tracker in the protection path
  TP<s>   no verifier, no motion rule, unverified horizon T_p = s seconds (E13, §3.8); TPinf = V4
  OFFlog  no feedback, IOM only, per-frame leverage and per-pixel-run contrast logged (E11, §3.5);
          masks must equal the archived paper_off masks
  V0      the unverified loop of J4 (configs/paper.toml as is); used on the clean datasets (J12 §3)

The clean stopped-object datasets of J12 (LASIESTA, SBM-RGBD) are run through ``work`` by
``experiments/j12_clean_runs.py``: PNG frames are read where a video has no JPEG frames, and
their masks are kept (``keep_masks``).

    python experiments/j11_runs.py --dataset <cdnet>/dataset --model <yolov10s.onnx> \
        --out <cdnet>/runs --workers 8 --variants V2log V5 DONLY TP1 ... OFFlog
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.config import Config  # noqa: E402
from abksvd.core.subspace import RobustSubspace  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from abksvd.perception.model import Crop  # noqa: E402
from abksvd.pipeline.engine import Pipeline  # noqa: E402
from abksvd.registry import MODELS  # noqa: E402
from abksvd.types import DetectionSource, TrackState  # noqa: E402

CONFIGS = ROOT / "code" / "abksvd-rpca" / "configs"
DEV = ("baseline", "dynamicBackground", "cameraJitter", "shadow", "thermal")
IOM = "intermittentObjectMotion"
RELAX = ["background.protect_requires_motion=false"]
FPS = 30.0
OLD = int(3 * FPS)                 # "stopped" = ground-truth foreground age >= 3 s
TP_GRID = {"TP1": 1.0, "TP2": 2.0, "TP5": 5.0, "TP10": 10.0, "TP15": 15.0, "TP30": 30.0, "TP60": 60.0,
           "TPinf": 1e9}
DONLY_EVERY = math.ceil(150.0 / (0.5 * 1000.0 / FPS))   # nominal look cost / per-frame grant = 9 frames
ARCHIVED = {"V2log": "j4_V2", "OFFlog": "paper_off", "TPinf": "j4_V4"}


def variant_spec(name: str, model: str) -> tuple[str, list[str]]:
    path = [f"ai.model.params.path={json.dumps(model)}"]
    if name == "V2log":
        return "paper_verifier.toml", path + RELAX
    if name == "V5":
        return "paper_verifier.toml", path + RELAX + ["track.revoke_after=2"]
    if name == "DONLY":
        return "paper.toml", []
    if name in TP_GRID:
        return "paper.toml", RELAX + [f"background.protect_still_s={TP_GRID[name]}"]
    if name == "OFFlog":
        return "paper.toml", ["background.protect_still_s=0.0"]
    if name == "V0":
        return "paper.toml", []
    raise ValueError(name)


def input_pattern(video) -> str:
    """CDnet frames are JPEG; the clean datasets of J12 are converted losslessly to PNG."""
    return "in*.jpg" if any(pathlib.Path(video.path, "input").glob("in*.jpg")) else "in*.png"


def box_mask(boxes, shape, margin: float) -> np.ndarray:
    h, w = shape
    m = np.zeros(shape, bool)
    for x0, y0, x1, y1 in boxes:
        px, py = margin * (x1 - x0), margin * (y1 - y0)
        c0, c1 = int(max(x0 - px, 0)), int(min(np.ceil(x1 + px), w))
        r0, r1 = int(max(y0 - py, 0)), int(min(np.ceil(y1 + py), h))
        if c1 > c0 and r1 > r0:
            m[r0:r1, c0:c1] = True
    return m


def upsample_float(grid: np.ndarray, factor: int, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour map of a work-grid field to sensor pixels (border replicated)."""
    up = np.repeat(np.repeat(grid, factor, axis=0), factor, axis=1)
    h, w = shape
    up = up[:h, :w]
    if up.shape != (h, w):
        up = np.pad(up, ((0, h - up.shape[0]), (0, w - up.shape[1])), mode="edge")
    return up


class DetectorOnly:
    """Protection from the detector alone: full-frame sweeps at the V2 budget, no tracker."""

    def __init__(self, model, modality, every: int) -> None:
        self.model, self.modality, self.every = model, modality, every
        self.boxes: list = []
        self.sweeps = 0

    def __call__(self, frame):
        if frame.index % self.every == 0:
            img = self.modality.ai_image(frame)
            h, w = img.shape[:2]
            dets = self.model.infer([Crop(img, (0.0, 0.0, float(w), float(h)), frame.index, frame.meta)])[0]
            self.boxes = [d.bbox for d in dets]
            self.sweeps += 1
        return list(self.boxes)


def work(args):
    warnings.filterwarnings("ignore", category=RuntimeWarning)     # nanmedian of empty pixel runs
    name, video, dataset, model, out, logs, archive, *rest = args
    keep_masks = bool(rest and rest[0])
    cfg_file, overrides = variant_spec(name, model)
    vdir = pathlib.Path(out) / f"j11_{name}" / video.category / video.name
    vdir.mkdir(parents=True, exist_ok=True)
    src = {"path": os.path.join(video.path, "input").replace("\\", "/"), "pattern": input_pattern(video),
           "fps": FPS}
    params = "{" + ", ".join(f"{k}={json.dumps(v)}" for k, v in src.items()) + "}"
    cfg = Config.load(str(CONFIGS / cfg_file), ['source.kind="images"', f"source.params={params}", "realtime=false",
                                                'device.profile="generic"', *overrides])
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    pipe.capture_layers = True
    bg = pipe.background.config
    log_looks = name in ("V2log", "V5")
    log_e11 = name == "OFFlog"
    donly = None
    if name == "DONLY":
        m = MODELS.create("onnx", path=model, decoder="yolo-nms", input_size=640, score_threshold=0.3,
                          threads=1, providers=["CPUExecutionProvider"], nominal_ms=150.0)
        m.load()
        donly = DetectorOnly(m, pipe.modality, DONLY_EVERY)
        pipe.protect_override = donly

    pending: list[tuple] = []
    looks: list[dict] = []
    if log_looks:
        trk = pipe.tracker
        orig_verify, orig_hit = trk.verify, trk._hit

        def verify(tid, found, label=None, score=0.0, bbox=None):
            tr = trk._find(tid)
            if tr is not None:
                pending.append(("roi", tid, bool(found), tuple(tr.bbox), tr.ai_hits > 0, tr.ai_miss_run))
            return orig_verify(tid, found, label, score, bbox)

        def hit(tr, det, t):
            if det.source is not DetectionSource.MOTION:
                pending.append(("fused", tr.id, True, tuple(tr.bbox), tr.ai_hits > 0, tr.ai_miss_run))
            return orig_hit(tr, det, t)

        trk.verify, trk._hit = verify, hit
    lock = {"fp_total": 0, "fp_verified": 0, "fp_unverified": 0, "old_fg": 0, "old_cov_verified": 0,
            "old_cov_unverified": 0}

    if log_e11:
        orig_project = RobustSubspace.project

        def project(self, x, protect=None):
            p = orig_project(self, x, protect)
            self._j11_last = (np.asarray(p.coeffs, np.float64), np.asarray(self.s[: p.coeffs.size], np.float64))
            return p

        RobustSubspace.project = project
        lev, rank = [], []
        buf = None
        runs_pix, runs_start, runs_c = [], [], []

    age = None
    busy, n, shape = [], 0, None
    same = diff = 0
    arch = ARCHIVED.get(name)
    # 1.0.0 kept only the IOM masks (development masks were deleted after scoring)
    arch_dir = None
    if arch and video.category == IOM:
        arch_dir = pathlib.Path(archive) / arch / video.category / video.name
    for frame in source:
        idx = frame.index + 1
        if idx > video.last:
            break
        split = None
        if log_looks:
            views = [tr for tr in pipe.tracker.views() if tr.state in (TrackState.CONFIRMED, TrackState.COASTING)]
            ver = [tr.bbox for tr in views if tr.verified]
            unv = [tr.bbox for tr in views if not tr.verified and (tr.moved or not bg.protect_requires_motion)
                   and tr.verified is None and tr.still_s < bg.protect_still_s]
            split = (ver, unv)
        pending.clear()
        t0 = time.perf_counter()
        res = pipe.process(frame)
        busy.append(time.perf_counter() - t0)
        if shape is None:
            shape = np.asarray(frame.data).shape[:2]
        fg = res.layers["foreground"] > 0 if res is not None else np.zeros((1, 1), bool)
        mask = cdnet.upsample_mask(fg, pipe.background.factor, shape)
        cdnet.write_mask(str(vdir / f"bin{idx:06d}.png"), mask)
        n += 1
        if arch_dir is not None and idx >= video.first:
            a = cdnet.as_binary(cdnet._read_png(str(arch_dir / f"bin{idx:06d}.png"))) == 255
            same, diff = (same + 1, diff) if np.array_equal(a, mask) else (same, diff + 1)
        if donly is not None:
            split = (list(donly.boxes), [])          # the boxes protect_override returned for this frame
        need_gt = log_looks or log_e11 or donly is not None
        if not need_gt:
            continue
        g = cdnet._read_png(video.gt_file(idx))
        g = g[..., 0] if g.ndim == 3 else g
        age = np.zeros(g.shape, np.int64) if age is None else age
        age = np.where(g == cdnet.MOTION, age + 1, 0)
        if log_e11:
            sub = pipe.background.subspace
            st = pipe.background._last
            last = getattr(sub, "_j11_last", None) if sub is not None else None
            if st is not None and st.phase == "tracking" and last is not None and last[0].size:
                v, s = last
                eta = float(np.sum(v ** 2 / s ** 2))
                f = sub.forgetting
                lev.append(eta / (f + eta))
                rank.append(int(v.size))
                z = np.abs(upsample_float(np.asarray(st.residual, np.float32), pipe.background.factor, g.shape)) / \
                    upsample_float(np.asarray(st.scale, np.float32) * np.ones(st.residual.shape, np.float32),
                                   pipe.background.factor, g.shape)
            else:
                lev.append(float("nan"))
                rank.append(0)
                z = None
            if buf is None:
                buf = np.full((15,) + g.shape, np.nan, np.float32)
            if z is not None:
                k = age - 16                                   # ages 16..30 (1-based) -> slots 0..14
                sel = (k >= 0) & (k < 15)
                rr, cc = np.nonzero(sel)
                buf[k[sel], rr, cc] = z[sel]
            done = age == 30
            if done.any():
                rr, cc = np.nonzero(done)
                med = np.nanmedian(buf[:, rr, cc], axis=0)
                runs_pix.append((rr * g.shape[1] + cc).astype(np.int32))
                runs_start.append(np.full(rr.size, idx - 29, np.int32))
                runs_c.append(med.astype(np.float32))
                buf[:, rr, cc] = np.nan
        if idx < video.first:
            continue
        known = (g != cdnet.OUTSIDE_ROI) & (g != cdnet.UNKNOWN)
        if log_looks:
            for kind, tid, found, box, was_verified, miss_run in pending:
                x0, y0, x1, y1 = box
                c0, c1 = max(int(x0), 0), min(int(math.ceil(x1)), g.shape[1])
                r0, r1 = max(int(y0), 0), min(int(math.ceil(y1)), g.shape[0])
                reg, kn, ag = g[r0:r1, c0:c1], known[r0:r1, c0:c1], age[r0:r1, c0:c1]
                nk = int(kn.sum())
                mot = (reg == cdnet.MOTION) & kn
                share_m = mot.sum() / nk if nk else float("nan")
                share_s = ((reg <= cdnet.SHADOW) & kn).sum() / nk if nk else float("nan")
                med_age = float(np.median(ag[mot])) / FPS if mot.any() else 0.0
                cls = "O" if nk and share_m >= 0.5 and med_age >= 3.0 else ("E" if nk and share_s >= 0.8 else "other")
                looks.append({"video": video.name, "frame": idx, "kind": kind, "track": tid, "found": int(found),
                              "was_verified": int(was_verified), "miss_run": miss_run,
                              "share_motion": round(float(share_m), 4), "share_static": round(float(share_s), 4),
                              "median_age_s": round(med_age, 2), "known_px": nk, "cls": cls})
        if split is not None:
            ver, unv = split
            mv = box_mask(ver, g.shape, bg.protect_margin)
            mu = box_mask(unv, g.shape, bg.protect_margin) & ~mv
            static = (g <= cdnet.SHADOW)
            fp = mask & static
            old = (age >= OLD) & (g == cdnet.MOTION)
            lock["fp_total"] += int(fp.sum())
            lock["fp_verified"] += int((fp & mv).sum())
            lock["fp_unverified"] += int((fp & mu).sum())
            lock["old_fg"] += int(old.sum())
            lock["old_cov_verified"] += int((old & mv).sum())
            lock["old_cov_unverified"] += int((old & mu).sum())
    pipe.close()
    if log_e11:
        RobustSubspace.project = orig_project
    cm = cdnet.evaluate_video(video, str(vdir))
    logs = pathlib.Path(logs)
    if log_looks and looks:
        (logs / "looks").mkdir(parents=True, exist_ok=True)
        with open(logs / "looks" / f"{name}_{video.name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(looks[0].keys()))
            w.writeheader()
            w.writerows(looks)
    if split is not None or log_looks:
        (logs / "lockin").mkdir(parents=True, exist_ok=True)
        extra = {"sweeps": donly.sweeps} if donly is not None else {}
        (logs / "lockin" / f"{name}_{video.name}.json").write_text(json.dumps({**lock, **extra}))
    if log_e11:
        (logs / "e11").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(logs / "e11" / f"{video.name}.npz", lev=np.array(lev), rank=np.array(rank),
                            pix=np.concatenate(runs_pix) if runs_pix else np.zeros(0, np.int32),
                            start=np.concatenate(runs_start) if runs_start else np.zeros(0, np.int32),
                            contrast=np.concatenate(runs_c) if runs_c else np.zeros(0, np.float32),
                            shape=np.array(shape), factor=pipe.background.factor)
    if video.category != IOM and not keep_masks:
        shutil.rmtree(vdir, ignore_errors=True)
    b = np.array(busy[100:] or busy) * 1e3
    return name, video.category, video.name, cm.tolist(), float(b.mean()), same, diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--results", default=str(HERE / "results" / "j11"))
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--archive", default=None, help="root of the archived 1.0.0 runs (default: --out)")
    ap.add_argument("--videos", nargs="*", default=None)
    args = ap.parse_args()
    res = pathlib.Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in args.variants:
        cats = [IOM] if name == "OFFlog" else [IOM, *DEV]
        for v in cdnet.list_videos(args.dataset, cats):
            if args.videos and v.name not in args.videos:
                continue
            jobs.append((name, v, args.dataset, args.model, args.out, str(res), args.archive or args.out))
    if args.max_frames:                              # smoke runs: score only the frames processed
        jobs = [(n, dataclasses.replace(v, last=min(v.last, args.max_frames)), *rest) for n, v, *rest in jobs]
    jobs.sort(key=lambda j: -(3 if j[0] in ("V2log", "V5", "DONLY") else 1) * j[1].last)
    started = time.time()
    raw = res / "raw.csv"
    new = not raw.exists()
    with Pool(args.workers, maxtasksperchild=1) as pool, open(raw, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["variant", "category", "video", "TP", "FP", "FN", "TN", "SE", "ms_mean", "masks_same",
                        "masks_diff"])
        for i, (name, cat, vid, cm, ms, same, diff) in enumerate(pool.imap_unordered(work, jobs)):
            w.writerow([name, cat, vid, *cm, f"{ms:.3f}", same, diff])
            fh.flush()
            print(f"{i + 1}/{len(jobs)} {name} {cat}/{vid} ({time.time() - started:.0f} s)", flush=True)
    env = {"elapsed_s": round(time.time() - started), "workers": args.workers, "jobs": len(jobs),
           "variants": args.variants}
    with open(res / "environment.jsonl", "a") as fh:
        fh.write(json.dumps(env) + "\n")


if __name__ == "__main__":
    main()
