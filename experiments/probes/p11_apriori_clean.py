"""P11 (J11 §3.1): E1's clean passes again, now with the leverages *before* the onset.

The a-priori predictors of the absorption law may use only what is known at the onset t₀.
E1 archived the clean passes from t₀ on (``experiments/results/e01/clean/*.npz``); this script
re-runs the same 120 clean passes (same seeds, same estimator) and stores the leverage of every
warm-up frame. The post-onset scores and leverages must equal the archived ones bit for bit,
which is checked and recorded.

    python experiments/probes/p11_apriori_clean.py --workers 4
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import absorption_lib as al  # noqa: E402
from e01_absorption_law import ACTIVITY, FS, SEEDS, scene_spec  # noqa: E402

RES = HERE.parent / "results"


def clean_pass(args):
    f, seed, activity = args
    spec = scene_spec(activity)
    rng = np.random.default_rng(seed)
    scene = al.Scene(spec, rng)
    t = 0
    cols = []
    for _ in range(60):
        cols.append(scene.background(t) + scene.noise())
        t += 1
    est = al.make_estimator("implemented", scene.d, f, np.column_stack(cols), spec.sigma)
    clean = al.Cleaner("soft", (spec.h, spec.w), 0)
    warm = int(min(max(300, 8 / (1 - f)), 1200))
    n_after = 700 if f < 0.99 else 1600
    pre_h, pre_rank, z, h = [], [], [], []
    U0 = None
    for k in range(-warm, n_after):
        x = scene.background(t) + scene.noise()
        t += 1
        proj = est.project(x)
        if k == 0:
            U0 = est.U[:, : proj.coeffs.size].astype(np.float64)
        if k < 0:
            pre_h.append(al.leverage(est, proj))
            pre_rank.append(proj.coeffs.size)
        else:
            h.append(al.leverage(est, proj))
            z.append(U0.T @ np.asarray(proj.background, np.float64))
        clean(est, x, proj)
    arch = np.load(RES / "e01" / "clean" / f"f{f}_seed{seed}_act{activity}.npz")
    same = bool(np.array_equal(arch["h"], np.array(h)) and np.array_equal(arch["z"], np.array(z)))
    out = RES / "p11"
    np.savez_compressed(out / f"pre_f{f}_seed{seed}_act{activity}.npz", pre_h=np.array(pre_h),
                        pre_rank=np.array(pre_rank))
    return f"f{f}_seed{seed}_act{activity}", same


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    (RES / "p11").mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(FS, SEEDS, ACTIVITY))
    with Pool(args.workers) as pool:
        res = dict(pool.map(clean_pass, jobs))
    (RES / "p11" / "reproduction.json").write_text(json.dumps(
        {"passes": len(res), "identical_to_archive": sum(res.values()),
         "different": sorted(k for k, v in res.items() if not v)}, indent=1))
    print(f"{sum(res.values())}/{len(res)} clean passes identical to the archived E1 clean passes")


if __name__ == "__main__":
    main()
