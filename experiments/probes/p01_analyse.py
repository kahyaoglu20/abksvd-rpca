"""Summarise probe P01: which absorption law matches the implemented estimator?

Reads experiments/results/p01/{summary.csv, trace_*.csv} (written by
p01_absorption_mechanism.py) and prints the numbers quoted in STATUS.md.

    python experiments/probes/p01_analyse.py
"""
from __future__ import annotations

import csv
import math
import pathlib

import numpy as np

RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "p01"
KAPPA = 2.5


def load() -> list[dict]:
    with open(RES / "summary.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def sweep(rows: list[dict]) -> None:
    soft = [r for r in rows if r["op"] == "soft" and r["centred"] == 0]
    rel = [r for r in rows if r["op"] == "release" and r["centred"] == 0]
    fin = [r for r in soft if math.isfinite(r["measured"])]
    l1_never = [r for r in fin if math.isinf(r["pred_L1"])]
    print(f"soft cleaning: {len(fin)}/{len(soft)} runs absorbed within the horizon; "
          f"{len(l1_never)} of them are runs where Proposition 1 (L1) predicts no absorption")
    ratios = np.array([r["measured"] / r["pred_L2"] for r in fin if r["pred_L2"] > 0])
    print(f"  measured / rank-one ramp (L2): median {np.median(ratios):.2f}, range {ratios.min():.2f}-{ratios.max():.2f}")
    big = [r for r in rel if r["area"] >= 100 and r["contrast"] >= 10]
    err = np.array([r["measured"] - min(r["pred_L1"], r["pred_L3"]) for r in big])
    print(f"release, area >= 100, contrast >= 10 ({len(big)} runs): measured - min(L1, L3) "
          f"median {np.median(err):+.1f} frames, range {err.min():+.0f} to {err.max():+.0f}")
    small = [r for r in rel if r["area"] <= 36]
    n_inf = sum(math.isinf(min(r["pred_L1"], r["pred_L3"]) - r["release"]) for r in small)
    print(f"release, area <= 36 ({len(small)} runs): {n_inf} runs where L1 and L3 predict no crossing yet "
          f"absorption is measured at {min(r['measured'] - r['release'] for r in small):.0f}-"
          f"{max(r['measured'] - r['release'] for r in small):.0f} frames after release")
    cen = sorted((r for r in rows if r["centred"] == 1), key=lambda r: r["area"])
    print("no mean image (centred), soft, f=0.97, c=10: area -> measured: "
          + ", ".join(f"{int(r['area'])}->{int(r['measured'])}" for r in cen))
    mean = sorted((r for r in soft if r["f"] == 0.97 and r["contrast"] == 10), key=lambda r: r["area"])
    print("with mean image,  soft, f=0.97, c=10: area -> measured: "
          + ", ".join(f"{int(r['area'])}->{int(r['measured'])}" for r in mean))


def leverage_check() -> None:
    """Leverage law: the fit over Ω gains h_t × (leak level) per frame, h_t = Σ_k v_k² / s_k²."""
    print("\nleverage law vs measured fit gain over the target (in noise sigma), f = 0.97, contrast 10:")
    for name, op in [("trace_f0.97_side3_c10_soft0.csv", "soft"), ("trace_f0.97_side10_c10_soft0.csv", "soft"),
                     ("trace_f0.97_side10_c10_release0.csv", "raw")]:
        a = np.loadtxt(RES / name, delimiter=",", skiprows=1)
        gain, lev = a[:, 2], a[:, 4]
        pred = np.empty_like(gain)
        pred[0] = gain[0]
        for i in range(len(gain) - 1):
            resid = 10.0 - pred[i]
            pred[i + 1] = pred[i] + lev[i] * (KAPPA if op == "soft" and resid > KAPPA else resid)
        rank1 = gain[0] + np.arange(len(gain)) * 0.03 * KAPPA if op == "soft" else None
        print(f"  {name}: mean h over first 20 frames {lev[:20].mean():.4f} (1 - f = 0.030)")
        for i in (5, 10, 20, 30):
            extra = f"   rank-one ramp {rank1[i]:5.2f}" if rank1 is not None else ""
            print(f"    k={i:2d}  measured {gain[i]:5.2f}   leverage law {pred[i]:5.2f}{extra}")


if __name__ == "__main__":
    sweep(load())
    leverage_check()
