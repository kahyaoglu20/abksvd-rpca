"""J12 §3–4: our variants on the clean stopped-object datasets (LASIESTA, SBM-RGBD).

Each job is ``j11_runs.work`` unchanged (same configs, detector, logging and scoring as on CDnet),
with PNG input and the masks kept. The dataset root is in the CDnet layout
(``experiments/j12_prepare.py``); every category folder under it is run.

    python experiments/j12_clean_runs.py --dataset <lasiesta>/dataset --model <yolov10s.onnx> \
        --out <lasiesta>/runs --results experiments/results/j12/lasiesta --workers 8 \
        --variants OFFlog V0 V2log DONLY V5
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code" / "abksvd-rpca" / "src"))
import j11_runs  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="mask root: <out>/j11_<variant>/<category>/<video>/")
    ap.add_argument("--results", required=True, help="raw.csv and logs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--categories", nargs="*", default=None)
    args = ap.parse_args()
    root = pathlib.Path(args.dataset)
    cats = args.categories or sorted(p.name for p in root.iterdir() if p.is_dir())
    videos = cdnet.list_videos(str(root), cats)
    assert videos, f"no videos under {root}"
    res = pathlib.Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    jobs = [(name, v, str(root), args.model, args.out, str(res), args.out, True)
            for name in args.variants for v in videos]
    jobs.sort(key=lambda j: -(3 if j[0] in ("V2log", "V5", "DONLY") else 1) * j[1].last)
    started = time.time()
    raw = res / "raw.csv"
    new = not raw.exists()
    with Pool(args.workers, maxtasksperchild=1) as pool, open(raw, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["variant", "category", "video", "TP", "FP", "FN", "TN", "SE", "ms_mean", "masks_same",
                        "masks_diff"])
        for i, (name, cat, vid, cm, ms, same, diff) in enumerate(pool.imap_unordered(j11_runs.work, jobs)):
            w.writerow([name, cat, vid, *cm, f"{ms:.3f}", same, diff])
            fh.flush()
            print(f"{i + 1}/{len(jobs)} {name} {cat}/{vid} ({time.time() - started:.0f} s)", flush=True)
    with open(res / "environment.jsonl", "a") as fh:
        fh.write(json.dumps({"elapsed_s": round(time.time() - started), "workers": args.workers,
                             "jobs": len(jobs), "variants": args.variants, "dataset": str(root)}) + "\n")


if __name__ == "__main__":
    main()
