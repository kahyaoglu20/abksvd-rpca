"""P02 (exploratory): idealised vs implemented estimator, and predicting absorption from the clean background.

For each (f, seed) a *clean* pass (no target) records, per frame after the
onset, the leverage h_t and the coefficients z_t of the fitted background in
the onset basis U₀ (counted components); with R₀ = diag(s₀²) these feed the
scalar leverage law and the vector RLS law (``absorption_lib``). The *target*
passes use the same noise stream (common random numbers) and measure the
absorption time and the fit gain over the target. Both estimators — the
implemented truncated iSVD and the exact weighted-window PCA — are run.

    python experiments/probes/p02_idealised.py --out experiments/results/p02
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import itertools  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import absorption_lib as al  # noqa: E402


def run_pass(kind: str, f: float, seed: int, spec: al.SceneSpec, side: int, contrast: float, op: str,
             release: int, n_after: int):
    """One pass. contrast 0 = clean pass. Returns per-frame records after the onset."""
    rng = np.random.default_rng(seed)
    scene = al.Scene(spec, rng)
    t = 0
    seed_cols = []
    for _ in range(60):
        seed_cols.append(scene.background(t) + scene.noise())
        t += 1
    est = al.make_estimator(kind, scene.d, f, np.column_stack(seed_cols), spec.sigma)
    clean = al.Cleaner(op, (spec.h, spec.w), release)
    om = al.square_support(spec, side).reshape(-1)
    warm = int(min(max(300, 8 / (1 - f)), 1200))
    rec = {"z": [], "h": [], "gain": [], "zmed": [], "rank": [], "s": []}
    U0 = s0 = None
    for k in range(-warm, n_after):
        b = scene.background(t)
        x = b + scene.noise()
        t += 1
        if k >= 0 and contrast:
            x = x.copy()
            x[om] += contrast * spec.sigma
        proj = est.project(x)
        if k == 0:
            r = proj.coeffs.size
            U0 = np.asarray(est.U[:, :r], np.float64).copy()
            s0 = np.asarray(est.s[:r], np.float64).copy()
        if k >= 0:
            rec["h"].append(al.leverage(est, proj))
            rec["z"].append(U0.T @ np.asarray(proj.background, np.float64))
            rec["gain"].append(float(np.mean(np.asarray(proj.background)[om] - b[om])) / spec.sigma)
            rec["zmed"].append(float(np.median(np.abs(np.asarray(proj.residual)[om]))) / proj.sigma)
            rec["rank"].append(proj.coeffs.size)
            rec["s"].append(np.pad(np.asarray(est.s, np.float64), (0, 6 - len(est.s)))[:6])
        clean(est, x, proj)
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["R0"] = np.diag(s0 ** 2)
    return rec


def measured_absorption(zmed: np.ndarray) -> int:
    below = 0
    for k, z in enumerate(zmed):
        below = below + 1 if z < al.K_DET else 0
        if below >= al.HOLD:
            return k - al.HOLD + 1
    return -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results/p02")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = al.SceneSpec()
    fs, seeds = (0.95, 0.97), (11, 12, 13)
    sides, contrasts = (3, 10, 22), (10.0, 20.0)
    ops = (("soft", 0), ("release", 0), ("release", 30))
    kinds = ("implemented", "ideal")
    if args.quick:
        fs, seeds, sides, contrasts, ops, kinds = (0.97,), (11,), (10,), (10.0,), (("soft", 0),), ("implemented", "ideal")
    n_after = 400
    rows = []
    started = time.time()
    for kind, f, seed in itertools.product(kinds, fs, seeds):
        base = run_pass(kind, f, seed, spec, 3, 0.0, "soft", 0, n_after)       # clean pass (soft cleaning)
        for side, c, (op, rel) in itertools.product(sides, contrasts, ops):
            tgt = run_pass(kind, f, seed, spec, side, c, op, rel, n_after)
            meas = measured_absorption(tgt["zmed"])
            k_s, g_s = al.predict_scalar(base["h"], c, op, release=rel)
            k_v, g_v = al.predict_rls(base["z"], base["R0"], f, c, op, release=rel)
            n = min(len(g_v), len(tgt["gain"]), 30)
            row = {"estimator": kind, "f": f, "seed": seed, "side": side, "area": side * side, "contrast": c,
                   "op": op, "release": rel, "measured": meas, "pred_scalar": k_s, "pred_rls": k_v,
                   "mean_h_first20": float(np.mean(base["h"][:20])), "peak_rank": int(tgt["rank"].max()),
                   "gain_err_rls_k10": float(g_v[min(10, n - 1)] - tgt["gain"][min(10, n - 1)]) if n else math.nan,
                   "gain_err_scalar_k10": float(g_s[min(10, n - 1)] - tgt["gain"][min(10, n - 1)]) if n else math.nan}
            rows.append(row)
            print(f"{kind:11s} f={f} seed={seed} area={side * side:3d} c={c:4.1f} {op:7s} T={rel:2d}  "
                  f"measured {meas:4d}  scalar {k_s:4d}  rls {k_v:4d}  peak rank {row['peak_rank']}", flush=True)
            if seed == seeds[0] and c == 10.0 and side in (3, 22):
                m = min(len(tgt["gain"]), 120)
                np.savetxt(out / f"trace_{kind}_f{f}_side{side}_{op}{rel}.csv",
                           np.column_stack([np.arange(m), tgt["gain"][:m], tgt["zmed"][:m], tgt["rank"][:m],
                                            base["h"][:m], tgt["s"][:m]]),
                           delimiter=",", header="k,gain,zmed,rank,h_clean,s1,s2,s3,s4,s5,s6", comments="")
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "environment.txt").write_text(f"NumPy {np.__version__}; threads {os.environ.get('OMP_NUM_THREADS')}; "
                                         f"elapsed {time.time() - started:.0f} s\n")


if __name__ == "__main__":
    main()
