"""E17 (J13 §3): does the absorption law survive scores that change fast?

E1's generator and estimator with the coefficients of the background patterns drawn from a stationary Gaussian AR(1)
process of correlation time tau_c (0: independent from frame to frame); "slow" is E1's sinusoid. Predictors from the clean
pass with the same noise:

* vector    the full recursion of Lemma 2: an update at frame s reaches frame t through z_t' R_s^{-1} z_s
* scalar    the same with the leverage of the frame itself, h_s
* const_r   constant gain r0 (1 - f)
* const_1   constant gain 1 - f

Scored on the runs without a rank crossing before absorption. Definitions and predictions: paper/steps/J13_gain_and_semantics.md.

    python experiments/e17_score_dynamics.py --workers 12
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
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import absorption_lib as al  # noqa: E402
import e01_absorption_law as e01  # noqa: E402

OUT = HERE / "results" / "e17"
FS = (0.90, 0.95, 0.97, 0.99)
SIDES = (4, 8)
CONTRASTS = (10.0, 20.0)
OPS = (("soft", 0), ("release", 30))
SEEDS = tuple(range(201, 211))
TAUS = ("slow", 100, 10, 0)
KAPPA = 2.5


class ARScene(al.Scene):
    """Scene whose pattern coefficients are a stationary AR(1) process instead of sinusoids."""

    def __init__(self, spec, rng, tau, seed) -> None:
        super().__init__(spec, rng)
        self.rho = 0.0 if tau == 0 else math.exp(-1.0 / tau)
        self.std = self.amp / math.sqrt(2.0)
        self.arng = np.random.default_rng(seed + 10_000)      # own stream: the noise of a seed stays the same
        self.series = [self.std * self.arng.standard_normal(self.std.size)]

    def background(self, t: int) -> np.ndarray:
        while len(self.series) <= t:
            eps = self.std * math.sqrt(1.0 - self.rho ** 2) * self.arng.standard_normal(self.std.size)
            self.series.append(self.rho * self.series[-1] + eps)
        return (self.mean + self.P @ self.series[t]).astype(np.float32)


def scene_for(tau, seed):
    if tau == "slow":
        return lambda spec, rng: _ORIG_SCENE(spec, rng)
    return lambda spec, rng: ARScene(spec, rng, tau, seed)


_ORIG_SCENE = al.Scene


def ramp(gain, contrast, op, release):
    """Scalar recursion with a given gain per frame."""
    g = below = 0
    for k, h in enumerate(gain):
        resid = contrast - g
        innov = (KAPPA if resid > KAPPA else resid) if op == "soft" else (0.0 if k < release else resid)
        g += h * innov
        below = below + 1 if resid < al.K_DET else 0
        if below >= al.HOLD:
            return k - al.HOLD + 1
    return -1


def job(args):
    f, seed, tau = args
    spec = e01.scene_spec(1.0)
    d = spec.h * spec.w
    n_after = 700 if f < 0.99 else 1600
    al.Scene = scene_for(tau, seed)            # run_pass builds its scene through al.Scene
    try:
        base = e01.run_pass(f, seed, spec, 3, 0.0, "soft", 0, n_after, record=True)
        eta = np.array(base["h"])
        lev = eta / (f + eta)
        r0 = int(base["rank"][0])
        rows = []
        for side, c, (op, rel) in itertools.product(SIDES, CONTRASTS, OPS):
            tgt = e01.run_pass(f, seed, spec, side, c, op, rel, n_after, record=False)
            cross = next((k for k, (rt, rb) in enumerate(zip(tgt["rank"], base["rank"])) if rt > rb), -1)
            vec, _, _ = e01.predict(base, f, side * side, c, op, rel, d)
            rows.append({"tau": tau, "f": f, "seed": seed, "side": side, "contrast": c, "op": op, "release": rel,
                         "measured": tgt["absorbed"], "measured_cross": cross, "onset_rank": r0,
                         "mean_lev": float(lev[:50].mean()), "vector": vec, "scalar": ramp(lev, c, op, rel),
                         "const_r": ramp(np.full(n_after, r0 * (1 - f)), c, op, rel),
                         "const_1": ramp(np.full(n_after, 1 - f), c, op, rel)})
    finally:
        al.Scene = _ORIG_SCENE
    return rows


PRED = ("vector", "scalar", "const_r", "const_1")


def score(sel, key):
    x2, lg = [], []
    for r in sel:
        if r[key] < 0:
            x2.append(False)
            continue
        p, m = max(r[key] - r["release"], 1), max(r["measured"] - r["release"], 1)
        x2.append(p / m <= 2.0 and m / p <= 2.0)
        lg.append(p / m)
    return {"n": len(sel), "never": sum(r[key] < 0 for r in sel), "within_x2": float(np.mean(x2)),
            "median_ratio": float(np.median(lg)) if lg else None}


def analyse(rows) -> dict:
    used = [r for r in rows if r["measured"] >= 0 and not 0 <= r["measured_cross"] <= r["measured"] + 1]
    out = {"runs": len(rows), "scored": len(used), "not_absorbed": sum(r["measured"] < 0 for r in rows), "by_tau": {},
           "by_tau_r2": {}}
    for tau in TAUS:
        s = [r for r in used if str(r["tau"]) == str(tau)]
        s2 = [r for r in s if r["onset_rank"] >= 2]
        out["by_tau"][str(tau)] = {k: score(s, k) for k in PRED}
        out["by_tau_r2"][str(tau)] = {k: score(s2, k) for k in PRED} if s2 else None
        out["by_tau"][str(tau)]["median_rank"] = float(np.median([r["onset_rank"] for r in s]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(FS, SEEDS, TAUS))
    if args.smoke:
        jobs = [(0.95, 299, t) for t in TAUS]          # a seed outside the declared ones
    started = time.time()
    with Pool(args.workers) as pool:
        rows = [r for res in pool.imap_unordered(job, jobs) for r in res]
    rows.sort(key=lambda r: (str(r["tau"]), r["f"], r["seed"], r["op"], r["side"], r["contrast"]))
    if args.smoke:
        print(len(rows), "rows,", round(time.time() - started), "s")
        return
    with open(OUT / "raw.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    res = analyse(rows)
    res["elapsed_s"] = round(time.time() - started)
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
