"""E1 (confirmatory): the two-mechanism absorption law vs the implemented estimator.

Question: does D* = min(D_lev, D_rank) (``theory/T1_absorption.md``), computed
from the *clean* background alone, predict the absorption time of
``RobustSubspace`` across forgetting factors, target sizes, contrasts,
cleaning operators and background activity?

Per job (f, seed, activity) one clean pass records the onset state (counted
basis U₀, s₀, σ̂) and per-frame coefficients z_t = U₀ᵀ b̂_t and leverages h_t;
then every (size, contrast, operator) target pass shares that noise stream
(common random numbers). Predictions:

* ``pred_lev``   vector RLS on z_t (Lemma A′), innovations from the operator;
* ``pred_rank``  first D with Σ_k f^{D−1−k}|Ω|ι_k² + d(σ̂/σ)² ≥ τ/σ² (noise-floor crossing),
                 with the same RLS innovations ι_k;
* ``pred``       min of the two;  ``pred_prop1`` the proposal's original formula.

Measured: absorption (median |e|/σ̂ over Ω below 3.89 for 5 frames) and the
first frame at which the target pass counts more components than the clean
pass did at the same frame (the crossing).

    python experiments/e01_absorption_law.py --out experiments/results/e01 --workers 12
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import absorption_lib as al  # noqa: E402

FS = (0.90, 0.95, 0.97, 0.99)
SIDES = (2, 4, 8, 14, 22, 32)
CONTRASTS = (5.0, 10.0, 20.0)
OPS = (("soft", 0), ("release", 30))
ACTIVITY = (0.5, 1.0, 2.0)            # scale of the drift amplitudes: sets the leverage
SEEDS = tuple(range(101, 111))


def scene_spec(activity: float) -> al.SceneSpec:
    return al.SceneSpec(drift_amp=(0.03 * activity, 0.02 * activity))


def run_pass(f, seed, spec, side, contrast, op, release, n_after, record):
    rng = np.random.default_rng(seed)
    scene = al.Scene(spec, rng)
    t = 0
    cols = []
    for _ in range(60):
        cols.append(scene.background(t) + scene.noise())
        t += 1
    est = al.make_estimator("implemented", scene.d, f, np.column_stack(cols), spec.sigma)
    clean = al.Cleaner(op, (spec.h, spec.w), release)
    om = al.square_support(spec, side).reshape(-1)
    warm = int(min(max(300, 8 / (1 - f)), 1200))
    out = {"z": [], "h": [], "rank": [], "zmed": []}
    below, absorbed = 0, -1
    for k in range(-warm, n_after):
        x = scene.background(t) + scene.noise()
        t += 1
        if k >= 0 and contrast:
            x[om] += contrast * spec.sigma
        proj = est.project(x)
        if k == 0:
            r = proj.coeffs.size
            out["U0"], out["s0"], out["sigma_hat"] = est.U[:, :r].astype(np.float64), est.s[:r].copy(), est.noise
            out["s_onset"] = np.asarray(est.s, np.float64).copy()
        if k >= 0:
            out["rank"].append(proj.coeffs.size)
            if record:
                out["h"].append(al.leverage(est, proj))
                out["z"].append(out["U0"].T @ np.asarray(proj.background, np.float64))
            if contrast:
                z = float(np.median(np.abs(proj.residual[om]))) / proj.sigma
                below = below + 1 if z < al.K_DET else 0
                if below >= al.HOLD:
                    absorbed = k - al.HOLD + 1
                    break
        clean(est, x, proj)
    out["absorbed"] = absorbed
    return out


def predict(base, f, area, contrast, op, release, d, kappa=2.5):
    """Vector RLS leverage law and the innovation-driven crossing, from the clean pass."""
    Z = np.array(base["z"])
    R = np.diag(base["s0"] ** 2)
    db = np.zeros(R.shape[0])
    ratio = base["sigma_hat"] / al.SceneSpec().sigma
    tau = (1.5 * ratio * (math.sqrt(d) + math.sqrt(1 / (1 - f)))) ** 2
    floor = d * ratio ** 2
    E, below, d_lev, d_rank = 0.0, 0, -1, -1
    for k, z in enumerate(Z):
        delta = float(db @ z)
        resid = contrast - delta
        if op == "soft":
            innov = kappa if resid > kappa else resid
        else:
            innov = 0.0 if k < release else resid
        E = f * E + area * innov ** 2
        if d_rank < 0 and E + floor >= tau:
            d_rank = k + 1                 # counted from the next projection on
        R = f * R + np.outer(z, z)
        db = db + np.linalg.solve(R, z) * innov
        below = below + 1 if resid < al.K_DET else 0
        if below >= al.HOLD and d_lev < 0:
            d_lev = k - al.HOLD + 1
        if d_lev >= 0 and d_rank >= 0:
            break
    cands = [v for v in (d_lev, d_rank) if v >= 0]
    return d_lev, d_rank, (min(cands) if cands else -1)


def prop1(f, area, contrast, op, release, d, kappa=2.5):
    n_eff = 1 / (1 - f)
    tau = (1.5 * (math.sqrt(d) + math.sqrt(n_eff))) ** 2
    lev = kappa if op == "soft" else contrast
    ratio = (1 - f) * tau / (area * lev ** 2)
    return release + math.ceil(math.log(1 - ratio) / math.log(f)) if ratio < 1 else -1


def job(args):
    f, seed, activity, out_dir = args
    spec = scene_spec(activity)
    d = spec.h * spec.w
    n_after = 700 if f < 0.99 else 1600
    base = run_pass(f, seed, spec, 3, 0.0, "soft", 0, n_after, record=True)
    # Keep the clean pass so predictors can be refined offline without re-running the estimator.
    np.savez_compressed(pathlib.Path(out_dir) / "clean" / f"f{f}_seed{seed}_act{activity}.npz",
                        z=np.array(base["z"]), h=np.array(base["h"]), rank=np.array(base["rank"]),
                        s0=base["s0"], s_onset=base["s_onset"], sigma_hat=base["sigma_hat"])
    rows = []
    for side, c, (op, rel) in itertools.product(SIDES, CONTRASTS, OPS):
        tgt = run_pass(f, seed, spec, side, c, op, rel, n_after, record=False)
        cross = next((k for k, (rt, rb) in enumerate(zip(tgt["rank"], base["rank"])) if rt > rb), -1)
        d_lev, d_rank, pred = predict(base, f, side * side, c, op, rel, d)
        rows.append({"f": f, "seed": seed, "activity": activity, "side": side, "area": side * side,
                     "contrast": c, "op": op, "release": rel, "measured": tgt["absorbed"],
                     "measured_cross": cross, "pred": pred, "pred_lev": d_lev, "pred_rank": d_rank,
                     "pred_prop1": prop1(f, side * side, c, op, rel, d),
                     "mean_h20": float(np.mean(base["h"][:20])), "sigma_ratio": base["sigma_hat"] / spec.sigma,
                     "onset_rank": int(base["rank"][0]), "horizon": n_after})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results/e01")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "clean").mkdir(exist_ok=True)
    jobs = [(*j, str(out)) for j in itertools.product(FS, SEEDS, ACTIVITY)]
    if args.quick:
        jobs = [(0.97, 101, 1.0, str(out))]
    started = time.time()
    rows = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            rows.extend(res)
            print(f"{i + 1}/{len(jobs)} jobs done ({time.time() - started:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["f"], r["activity"], r["seed"], r["op"], r["side"], r["contrast"]))
    with open(out / "raw.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "environment.json").write_text(json.dumps({
        "platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
        "numpy": np.__version__, "threads_per_worker": os.environ.get("OMP_NUM_THREADS"), "workers": args.workers,
        "elapsed_s": round(time.time() - started), "jobs": len(jobs), "rows": len(rows)}, indent=1))


if __name__ == "__main__":
    main()
