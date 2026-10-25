"""Run the abksvd pipeline on CDnet 2014 videos and score it with the official rules.

Writes ``bin%06d.png`` masks (0/255, full resolution) per video in the
benchmark's folder layout, then the confusion matrices and metrics:

    <out>/<tag>/<category>/<video>/bin000001.png ...
    <out>/<tag>/cm.csv            per-video TP FP FN TN SE + metrics
    <out>/<tag>/summary.json      per-category means, overall, run settings, timing

The service level is pinned (no governor changes: results must not depend on
timing), ``realtime=false``, no vision model. The mask scored is the
detector's per-pixel foreground decision on the work grid, mapped back to
sensor pixels by nearest neighbour.

    python experiments/cdnet_run.py --dataset data/cdnet2014/dataset --tag feedback_on \
        --categories intermittentObjectMotion baseline
    python experiments/cdnet_run.py ... --tag feedback_off --set background.protect_still_s=0.0
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))

from abksvd.config import Config  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from abksvd.pipeline.engine import Pipeline  # noqa: E402


def oracle_boxes(video: cdnet.Video, min_area: int = 20):
    """Upper-bound diagnostic: protect the boxes of ground-truth motion components.

    Uses the *current* frame's ground truth, so it measures what perfect
    tracking could deliver to the background model — never a method result.
    """
    from scipy import ndimage

    def boxes(frame) -> list:
        i = frame.index + 1
        if not os.path.exists(video.gt_file(i)):
            return []
        g = cdnet._read_png(video.gt_file(i))
        g = g[..., 0] if g.ndim == 3 else g
        lab, n = ndimage.label(g == cdnet.MOTION)
        out = []
        for k, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is not None and np.count_nonzero(lab[sl] == k) >= min_area:
                out.append((float(sl[1].start), float(sl[0].start), float(sl[1].stop), float(sl[0].stop)))
        return out
    return boxes


def run_video(video: cdnet.Video, out_dir: pathlib.Path, overrides: list[str], fps: float,
              max_frames: int | None, oracle: bool = False, config: str | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    src = {"path": os.path.join(video.path, "input").replace("\\", "/"), "pattern": "in*.jpg", "fps": fps}
    params = "{" + ", ".join(f'{k}={json.dumps(v)}' for k, v in src.items()) + "}"
    cfg = Config.load(config, ['source.kind="images"', f"source.params={params}", "realtime=false",
                               'device.profile="generic"', *overrides])
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    pipe.capture_layers = True
    if oracle:
        pipe.protect_override = oracle_boxes(video)
    busy, n = [], 0
    shape = None
    for frame in source:
        idx = frame.index + 1                        # CDnet numbers frames from 1
        if max_frames and idx > max_frames:
            break
        t0 = time.perf_counter()
        res = pipe.process(frame)
        busy.append(time.perf_counter() - t0)
        if shape is None:
            shape = np.asarray(frame.data).shape[:2]
        fg = res.layers["foreground"] > 0 if res is not None else np.zeros((1, 1), bool)
        mask = cdnet.upsample_mask(fg, pipe.background.factor, shape)
        cdnet.write_mask(str(out_dir / f"bin{idx:06d}.png"), mask)
        n += 1
    pipe.close()
    b = np.array(busy[100:] or busy) * 1e3
    return {"frames": n, "grid": list(pipe.background.grid), "factor": pipe.background.factor,
            "ms_mean": float(b.mean()), "ms_median": float(np.median(b)), "ms_p95": float(np.percentile(b, 95))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, help="folder holding the category folders")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results" / "cdnet"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--videos", nargs="*", default=None, help="restrict to these video names")
    ap.add_argument("--config", default=None, help="TOML configuration (e.g. configs/paper.toml)")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="config override")
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate assumed for timestamps")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--score-only", action="store_true", help="re-score existing masks")
    ap.add_argument("--oracle-protect", action="store_true",
                    help="DIAGNOSTIC upper bound: protect ground-truth motion boxes instead of tracks")
    args = ap.parse_args()

    root = pathlib.Path(args.out) / args.tag
    videos = cdnet.list_videos(args.dataset, args.categories)
    if args.videos:
        videos = [v for v in videos if v.name in args.videos]
    if args.max_frames:      # smoke runs: score only the frames that were processed
        videos = [dataclasses.replace(v, last=min(v.last, args.max_frames)) for v in videos]
    if not videos:
        raise SystemExit(f"no CDnet videos found under {args.dataset}")
    timing, cms = {}, {}
    for v in videos:
        vdir = root / v.category / v.name
        if not args.score_only:
            t0 = time.time()
            timing[f"{v.category}/{v.name}"] = run_video(v, vdir, args.overrides, args.fps, args.max_frames,
                                                           args.oracle_protect, args.config)
            print(f"{v.category}/{v.name}: {timing[f'{v.category}/{v.name}']['frames']} frames in "
                  f"{time.time() - t0:.0f} s", flush=True)
        cms[(v.category, v.name)] = cdnet.evaluate_video(v, str(vdir))
    s = cdnet.summarise(cms)
    with open(root / "cm.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "video", "TP", "FP", "FN", "TN", "SE", *cdnet.METRICS])
        for (c, name), cm in cms.items():
            m = s["videos"][(c, name)]
            w.writerow([c, name, *cm.tolist(), *(f"{m[k]:.10f}" for k in cdnet.METRICS)])
    summary = {"tag": args.tag, "config": args.config, "overrides": args.overrides, "fps_assumed": args.fps,
               "oracle_protect": args.oracle_protect,
               "categories": s["categories"], "overall": s["overall"], "timing": timing,
               "environment": f"{platform.platform()} | Python {platform.python_version()} | NumPy {np.__version__}"
                              f" | threads {os.environ.get('OMP_NUM_THREADS')}"}
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    for c, m in s["categories"].items():
        print(f"{c:26s} F {m['fmeasure']:.4f}  Re {m['recall']:.4f}  Pr {m['precision']:.4f}  PWC {m['pwc']:.3f}")


if __name__ == "__main__":
    main()
