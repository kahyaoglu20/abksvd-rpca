"""J4 E7-policy: protection-policy variants V0–V4 on IOM + the development split.

Protocol declared in paper/steps/J04_protection_policy.md ("Execution protocol E7-policy")
before any verifier run. Front-end frozen (configs/paper.toml). IOM masks are kept (retention
analysis); development masks are deleted after scoring.

    python experiments/j4_policy_runs.py --dataset <cdnet>/dataset --model <yolov10s.onnx> \
        --out <cdnet>/runs --workers 12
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
DEV = ("baseline", "dynamicBackground", "cameraJitter", "shadow", "thermal")
RELAX = ["background.protect_requires_motion=false"]
NOEXP = ["background.protect_still_s=1e9"]


def variants(model: str) -> dict[str, tuple[str, list[str]]]:
    path = [f'ai.model.params.path={json.dumps(model)}']
    return {
        "V0": ("paper.toml", []),
        "V4": ("paper.toml", RELAX + NOEXP),
        "V1": ("paper_verifier.toml", path),
        "V2": ("paper_verifier.toml", path + RELAX),
        "V3": ("paper_verifier.toml", path + RELAX + NOEXP),
    }


def work(args):
    vid_name, (cfg_file, overrides), video, out = args
    vdir = pathlib.Path(out) / f"j4_{vid_name}" / video.category / video.name
    t0 = time.time()
    timing = run_video(video, vdir, overrides, 30.0, None, False, str(CONFIGS / cfg_file))
    cm = cdnet.evaluate_video(video, str(vdir))
    if video.category != "intermittentObjectMotion":
        shutil.rmtree(vdir, ignore_errors=True)
    return vid_name, video.category, video.name, cm.tolist(), timing["ms_mean"], time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--results", default=str(HERE / "results" / "j4_policy"))
    args = ap.parse_args()
    res = pathlib.Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    videos = cdnet.list_videos(args.dataset, ["intermittentObjectMotion", *DEV])
    jobs = [(n, spec, v, args.out) for n, spec in variants(args.model).items() for v in videos]
    jobs.sort(key=lambda j: -j[2].last)
    started = time.time()
    with Pool(args.workers) as pool, open(res / "raw.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "category", "video", "TP", "FP", "FN", "TN", "SE", "ms_mean", "wall_s"])
        for i, (n, cat, vid, cm, ms, wall) in enumerate(pool.imap_unordered(work, jobs)):
            w.writerow([n, cat, vid, *cm, f"{ms:.3f}", f"{wall:.1f}"])
            fh.flush()
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(jobs)} ({time.time() - started:.0f} s)", flush=True)
    (res / "environment.json").write_text(json.dumps({"elapsed_s": round(time.time() - started),
                                                       "workers": args.workers, "jobs": len(jobs)}))


if __name__ == "__main__":
    main()
