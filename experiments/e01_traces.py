"""E1 traces (illustration): per-frame residual contrast of a stopped target vs the absorption law.

Same scene, estimator, cleaning and prediction as ``e01_absorption_law.py`` (f = 0.97, seed 101,
activity 1, contrast 10 sigma, soft cleaning). For a small target (|Omega| = 16, leverage ramp) and a
large one (|Omega| = 1024, rank crossing) it records, per frame after the stop, the measured
residual contrast median|e|/sigma_hat on Omega and the counted rank, next to the predicted
contrast trajectory c - delta_k of the RLS recursion (Lemma 2) and the predicted crossing time.

    python experiments/e01_traces.py
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import absorption_lib as al  # noqa: E402
from e01_absorption_law import run_pass, scene_spec  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "results" / "e01_traces"
F, SEED, ACTIVITY, CONTRAST, OP, RELEASE = 0.97, 101, 1.0, 10.0, "soft", 0
SIDES = (4, 32)
N_AFTER = 400


def measured_trace(spec, side):
    """Residual contrast and counted rank per frame, continuing past absorption."""
    rng = np.random.default_rng(SEED)
    scene = al.Scene(spec, rng)
    t, cols = 0, []
    for _ in range(60):
        cols.append(scene.background(t) + scene.noise())
        t += 1
    est = al.make_estimator("implemented", scene.d, F, np.column_stack(cols), spec.sigma)
    clean = al.Cleaner(OP, (spec.h, spec.w), RELEASE)
    om = al.square_support(spec, side).reshape(-1)
    warm = int(min(max(300, 8 / (1 - F)), 1200))
    z, rank = [], []
    for k in range(-warm, N_AFTER):
        x = scene.background(t) + scene.noise()
        t += 1
        if k >= 0:
            x[om] += CONTRAST * spec.sigma
        proj = est.project(x)
        if k >= 0:
            z.append(float(np.median(np.abs(proj.residual[om]))) / proj.sigma)
            rank.append(int(proj.coeffs.size))
        clean(est, x, proj)
    return np.array(z), np.array(rank)


def predicted_trace(base, area, d, kappa=2.5):
    """c - delta_k of the vector RLS recursion and the predicted crossing frame (as in predict())."""
    Z = np.array(base["z"])
    R = np.diag(base["s0"] ** 2)
    db = np.zeros(R.shape[0])
    ratio = base["sigma_hat"] / al.SceneSpec().sigma
    tau = (1.5 * ratio * (math.sqrt(d) + math.sqrt(1 / (1 - F)))) ** 2
    floor = d * ratio ** 2
    E, d_rank, resid_k = 0.0, -1, []
    for k, zk in enumerate(Z):
        resid = CONTRAST - float(db @ zk)
        resid_k.append(resid)
        innov = kappa if resid > kappa else resid
        E = F * E + area * innov ** 2
        if d_rank < 0 and E + floor >= tau:
            d_rank = k + 1
        R = F * R + np.outer(zk, zk)
        db = db + np.linalg.solve(R, zk) * innov
    return np.array(resid_k), d_rank


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = scene_spec(ACTIVITY)
    d = spec.h * spec.w
    base = run_pass(F, SEED, spec, 0, 0.0, OP, RELEASE, N_AFTER, record=True)
    meta = {"f": F, "seed": SEED, "activity": ACTIVITY, "contrast": CONTRAST, "op": OP,
            "kappa_det": al.K_DET, "clean_rank": [int(r) for r in base["rank"]]}
    for side in SIDES:
        z, rank = measured_trace(spec, side)
        pred, d_rank = predicted_trace(base, side * side, d)
        np.savetxt(OUT / f"side{side}.csv", np.column_stack([np.arange(z.size), z, rank, pred[:z.size]]),
                   delimiter=",", header="k,z_measured,rank,z_predicted", comments="")
        meta[f"side{side}_pred_crossing"] = d_rank
        print(f"side {side}: predicted crossing {d_rank}, measured below threshold at "
              f"{int(np.argmax(z < al.K_DET)) if (z < al.K_DET).any() else -1}", flush=True)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
