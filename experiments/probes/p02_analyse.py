"""Summarise P02: prediction errors of the scalar and vector RLS laws; ideal vs implemented."""
import csv
import pathlib

import numpy as np

RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "p02"
rows = list(csv.DictReader(open(RES / "summary.csv")))
for r in rows:
    for k in ("measured", "pred_scalar", "pred_rls", "release", "area", "seed", "peak_rank"):
        r[k] = int(float(r[k]))
    for k in ("f", "contrast"):
        r[k] = float(r[k])


def err(r, key):
    """Relative error of the predicted time *after release* (raw learning starts at T_rel)."""
    m, p = r["measured"] - r["release"], r[key] - r["release"]
    return (p - m) / max(m, 1)


for kind in ("implemented", "ideal"):
    for op, rel in (("soft", 0), ("release", 0), ("release", 30)):
        sel = [r for r in rows if r["estimator"] == kind and r["op"] == op and r["release"] == rel and r["measured"] >= 0]
        for key in ("pred_scalar", "pred_rls"):
            e = np.array([err(r, key) for r in sel if r[key] >= 0])
            print(f"{kind:11s} {op:7s} T={rel:2d} {key:11s} n={e.size:2d}  median rel. err {np.median(e):+.2f}  "
                  f"median |err| {np.median(np.abs(e)):.2f}  within 20%: {np.mean(np.abs(e) <= 0.2):.2f}")
pairs = {}
for r in rows:
    pairs.setdefault((r["f"], r["seed"], r["area"], r["contrast"], r["op"], r["release"]), {})[r["estimator"]] = r["measured"]
d = np.array([v["implemented"] - v["ideal"] for v in pairs.values() if len(v) == 2])
print(f"\nimplemented - ideal measured absorption: median {np.median(d):+.0f}, mean |diff| {np.mean(np.abs(d)):.1f}, max |diff| {np.max(np.abs(d))}")
print("\nlargest RLS misses (implemented):")
bad = sorted((r for r in rows if r["estimator"] == "implemented" and r["measured"] >= 0),
             key=lambda r: -abs(err(r, "pred_rls")))[:10]
for r in bad:
    print(f"  f={r['f']} seed={r['seed']} area={r['area']:3d} c={r['contrast']:4.1f} {r['op']:7s} T={r['release']:2d} "
          f"measured {r['measured']:3d} scalar {r['pred_scalar']:3d} rls {r['pred_rls']:3d} peak rank {r['peak_rank']}")


# ---- combined law: D* = min(D_lev (vector RLS), D_rank (crossing with noise floor)) -------------
D = 120 * 160
KAPPA = 2.5


def d_rank(r):
    """Early-phase crossing: leak energy |Ω|·ι²·(1−f^D)/(1−f) plus the noise slot dσ² reaches τ (σ units)."""
    f, n_eff = r["f"], 1.0 / (1.0 - r["f"])
    tau = (1.5 * (np.sqrt(D) + np.sqrt(n_eff))) ** 2
    lev = KAPPA if r["op"] == "soft" else r["contrast"]
    need = (tau - D) * (1 - f) / (r["area"] * lev ** 2)       # required 1 − f^D
    if need >= 1:
        return None
    return r["release"] + int(np.ceil(np.log(1 - need) / np.log(f)))


print("\ncombined law  D* = min(D_lev[RLS], D_rank[noise-floor crossing]), errors after release:")
for kind in ("implemented", "ideal"):
    for op, rel in (("soft", 0), ("release", 0), ("release", 30)):
        sel = [r for r in rows if r["estimator"] == kind and r["op"] == op and r["release"] == rel and r["measured"] >= 0]
        e, which = [], []
        for r in sel:
            cands = [p for p in (r["pred_rls"] if r["pred_rls"] >= 0 else None, d_rank(r)) if p is not None]
            p = min(cands)
            which.append("rank" if d_rank(r) is not None and p == d_rank(r) else "lev")
            m = r["measured"] - r["release"]
            e.append(((p - r["release"]) - m) / max(m, 1))
        e = np.abs(np.array(e))
        print(f"  {kind:11s} {op:7s} T={rel:2d} n={e.size}  median |rel err| {np.median(e):.2f}  within 20%: {np.mean(e <= .2):.2f}"
              f"  rank-limited: {which.count('rank')}")
abs_err = []
for r in rows:
    if r["estimator"] != "implemented" or r["measured"] < 0:
        continue
    cands = [p for p in (r["pred_rls"] if r["pred_rls"] >= 0 else None, d_rank(r)) if p is not None]
    abs_err.append(abs(min(cands) - r["measured"]))
abs_err = np.array(abs_err)
print(f"\nimplemented, all ops: |predicted - measured| median {np.median(abs_err):.0f} frames, "
      f"90th pct {np.percentile(abs_err, 90):.0f}, within 3 frames {np.mean(abs_err <= 3):.2f}, within 10 frames {np.mean(abs_err <= 10):.2f}")
