"""J2: front-end grid on the CDnet development split (plan: paper/steps/J02_frontend_tuning.md).

Development split (D16): baseline, dynamicBackground, cameraJitter, shadow,
thermal. IOM and the 2014-only categories are never touched here. Masks are
written, scored by the validated evaluator, then deleted; only confusion
matrices and timing are kept.

    python experiments/j2_frontend_grid.py --dataset <cdnet>/dataset --tmp <scratch dir> --workers 12
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402
from cdnet_run import run_video  # noqa: E402

DEV = ("baseline", "dynamicBackground", "cameraJitter", "shadow", "thermal")
GRID = {
    "max_pixels": (20000, 80000),
    "pfa": (1e-4, 1e-3, 1e-2),
    "median": (0, 3, 5),
    "stabilize": (False, True),
}


def configs() -> list[tuple[str, list[str]]]:
    out = []
    for mp, pfa, med, stab in itertools.product(*GRID.values()):
        name = f"mp{mp}_pfa{pfa:g}_med{med}_stab{int(stab)}"
        out.append((name, [f"background.max_pixels={mp}", f"detect.pfa={pfa}", f"detect.median={med}",
                           f"background.stabilize={'true' if stab else 'false'}"]))
    return out


def work(args):
    name, overrides, video, tmp = args
    vdir = pathlib.Path(tmp) / name / video.category / video.name
    t0 = time.time()
    timing = run_video(video, vdir, overrides, 30.0, None)
    cm = cdnet.evaluate_video(video, str(vdir))
    shutil.rmtree(vdir, ignore_errors=True)
    return name, video.category, video.name, cm.tolist(), timing["ms_mean"], time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tmp", required=True, help="scratch folder for masks (deleted after scoring)")
    ap.add_argument("--out", default=str(HERE / "results" / "j2"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = cdnet.list_videos(args.dataset, DEV)
    assert all(v.category in DEV for v in videos)
    jobs = [(n, o, v, args.tmp) for n, o in configs() for v in videos]
    jobs.sort(key=lambda j: -(j[2].last))          # long videos first: better load balance
    started = time.time()
    rows = []
    with Pool(args.workers) as pool, open(out / "raw.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "category", "video", "TP", "FP", "FN", "TN", "SE", "ms_mean", "wall_s"])
        for i, (name, cat, vid, cm, ms, wall) in enumerate(pool.imap_unordered(work, jobs)):
            w.writerow([name, cat, vid, *cm, f"{ms:.3f}", f"{wall:.1f}"])
            fh.flush()
            rows.append((name, cat, vid, np.array(cm), ms))
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(jobs)} ({time.time() - started:.0f} s)", flush=True)
    summarise(rows, out)


def summarise(rows, out: pathlib.Path) -> None:
    by_cfg: dict[str, dict] = {}
    for name, cat, vid, cm, ms in rows:
        by_cfg.setdefault(name, {"cms": {}, "ms": []})
        by_cfg[name]["cms"][(cat, vid)] = cm
        by_cfg[name]["ms"].append(ms)
    table = []
    for name, d in by_cfg.items():
        s = cdnet.summarise(d["cms"])
        table.append({"config": name, "dev_F": s["overall"]["fmeasure"],
                      **{f"F_{c}": s["categories"][c]["fmeasure"] for c in DEV if c in s["categories"]},
                      "ms_mean": float(np.mean(d["ms"]))})
    table.sort(key=lambda r: -r["dev_F"])
    (out / "summary.json").write_text(json.dumps(table, indent=1))
    for r in table:
        print(f"{r['config']:34s} dev F {r['dev_F']:.4f}  " +
              " ".join(f"{c[:6]} {r['F_' + c]:.3f}" for c in DEV) + f"  {r['ms_mean']:.1f} ms")


if __name__ == "__main__":
    main()
