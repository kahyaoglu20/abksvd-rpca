"""Held-out evaluation (D24): the frozen method on the 22 videos of the 2014-only categories.

Variants: V2 (frozen method), V0 (same front-end, no model), off (no feedback). Run once; the
numbers are reported as they come. Masks deleted after scoring (confusion matrices kept).

    python experiments/heldout_runs.py --dataset <cdnet>/dataset --model <onnx> --out <tmp> --workers 12
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402
from cdnet_run import run_video  # noqa: E402

CONFIGS = HERE.parent / "code" / "abksvd-rpca" / "configs"
HELD = ("badWeather", "lowFramerate", "nightVideos", "PTZ", "turbulence")


def work(args):
    name, cfg, overrides, video, out = args
    vdir = pathlib.Path(out) / f"heldout_{name}" / video.category / video.name
    timing = run_video(video, vdir, overrides, 30.0, None, False, str(CONFIGS / cfg))
    cm = cdnet.evaluate_video(video, str(vdir))
    shutil.rmtree(vdir, ignore_errors=True)
    return name, video.category, video.name, cm.tolist(), timing["ms_mean"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    res = HERE / "results" / "heldout"
    res.mkdir(parents=True, exist_ok=True)
    path = [f"ai.model.params.path={json.dumps(args.model)}", "background.protect_requires_motion=false"]
    variants = {"V2": ("paper_verifier.toml", path), "V0": ("paper.toml", []),
                "off": ("paper.toml", ["background.protect_still_s=0.0"])}
    videos = cdnet.list_videos(args.dataset, HELD)
    jobs = [(n, c, o, v, args.out) for n, (c, o) in variants.items() for v in videos]
    jobs.sort(key=lambda j: -j[3].last)
    t0 = time.time()
    with Pool(args.workers) as pool, open(res / "raw.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "category", "video", "TP", "FP", "FN", "TN", "SE", "ms_mean"])
        for i, (n, cat, vid, cm, ms) in enumerate(pool.imap_unordered(work, jobs)):
            w.writerow([n, cat, vid, *cm, f"{ms:.3f}"])
            fh.flush()
            print(f"{i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    (res / "done.json").write_text(json.dumps({"elapsed_s": round(time.time() - t0), "jobs": len(jobs)}))


if __name__ == "__main__":
    main()
