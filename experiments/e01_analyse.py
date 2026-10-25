"""E1 analysis: accuracy of the two-mechanism absorption law vs Proposition 1 (as proposed).

Reads experiments/results/e01/raw.csv; writes analysis.txt and figures.
Headline set: contrast >= 10σ (5σ lies within 1.3σ of the detection
threshold and is reported separately). Errors are measured *after release*
(the release horizon is a design constant both sides share).

    python experiments/e01_analyse.py
"""
from __future__ import annotations

import csv
import pathlib

import numpy as np

RES = pathlib.Path(__file__).resolve().parent / "results" / "e01"
RNG = np.random.default_rng(0)


def load() -> list[dict]:
    rows = list(csv.DictReader(open(RES / "raw.csv")))
    for r in rows:
        for k, v in r.items():
            if k != "op":
                r[k] = float(v)
    return rows


def boot_median(x: np.ndarray, n: int = 2000) -> tuple[float, float, float]:
    if x.size == 0:
        return (np.nan, np.nan, np.nan)
    idx = RNG.integers(0, x.size, (n, x.size))
    meds = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def errors(rows, key):
    """|pred − measured| in frames, and relative to the post-release absorption time."""
    a, rel = [], []
    for r in rows:
        if r["measured"] < 0 or r[key] < 0:
            continue
        m = r["measured"] - r["release"]
        p = r[key] - r["release"]
        a.append(abs(p - m))
        rel.append(abs(p - m) / max(m, 1.0))
    return np.array(a), np.array(rel)


def main() -> None:
    rows = load()
    out = []
    say = out.append
    head = [r for r in rows if r["contrast"] >= 10]
    near = [r for r in rows if r["contrast"] < 10]
    say(f"E1: {len(rows)} runs ({len(head)} headline with contrast >= 10, {len(near)} at contrast 5)")
    cens = [r for r in head if r["measured"] < 0]
    say(f"not absorbed within the horizon: {len(cens)} headline runs; of these, predicted beyond the horizon or never: "
        f"{sum(1 for r in cens if r['pred'] < 0 or r['pred'] >= r['horizon'])}")
    never = [r for r in head if r["measured"] >= 0 and r["pred_prop1"] < 0]
    say(f"absorbed although Proposition 1 (as proposed) predicts never: {len(never)} of "
        f"{sum(1 for r in head if r['measured'] >= 0)} absorbed headline runs")
    say("")
    say("prediction errors on absorbed headline runs (median with bootstrap 95% CI):")
    for key, name in (("pred", "two-mechanism law"), ("pred_lev", "leverage only"), ("pred_rank", "crossing only"),
                      ("pred_prop1", "Proposition 1 (proposed)")):
        a, rel = errors(head, key)
        m, lo, hi = boot_median(rel)
        say(f"  {name:26s} n={a.size:4d}  |err| median {np.median(a) if a.size else np.nan:5.1f} frames, "
            f"within 3: {np.mean(a <= 3) if a.size else np.nan:.2f}, within 10: {np.mean(a <= 10) if a.size else np.nan:.2f}; "
            f"relative median {m:.3f} [{lo:.3f}, {hi:.3f}]")
    say("")
    say("two-mechanism law by operator / forgetting factor / activity (headline):")
    for label, sel in [(f"op={op}", [r for r in head if r["op"] == op]) for op in ("soft", "release")] + \
                      [(f"f={f}", [r for r in head if r["f"] == f]) for f in sorted({r["f"] for r in head})] + \
                      [(f"activity={a}", [r for r in head if r["activity"] == a]) for a in sorted({r["activity"] for r in head})]:
        a, rel = errors(sel, "pred")
        m, lo, hi = boot_median(rel)
        say(f"  {label:14s} n={a.size:4d}  |err| median {np.median(a):5.1f}  within 3: {np.mean(a <= 3):.2f}  "
            f"relative median {m:.3f} [{lo:.3f}, {hi:.3f}]")
    say("")
    cr = [r for r in head if r["measured_cross"] >= 0 and r["pred_rank"] >= 0]
    d = np.array([r["pred_rank"] - r["measured_cross"] for r in cr])
    say(f"crossing time, predicted - measured (runs where both exist, n={d.size}): median {np.median(d):+.1f}, "
        f"IQR [{np.percentile(d, 25):+.1f}, {np.percentile(d, 75):+.1f}]")
    which = {"leverage": 0, "crossing": 0}
    for r in head:
        if r["measured"] >= 0:
            which["crossing" if 0 <= r["measured_cross"] <= r["measured"] + 1 else "leverage"] += 1
    say(f"measured mechanism (crossing observed by absorption time): {which}")
    say("")
    a, rel = errors(near, "pred")
    say(f"contrast 5 (near threshold): n={a.size}, |err| median {np.median(a):.1f}, within 3: {np.mean(a <= 3):.2f} "
        f"— absorption times there are sensitive to the noise estimate")
    text = "\n".join(out)
    (RES / "analysis.txt").write_text(text + "\n")
    print(text)
    figure(head)


def figure(rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    for ax, key, title in ((axes[0], "pred", "Two-mechanism law (this work)"),
                           (axes[1], "pred_prop1", "Proposition 1 as proposed")):
        for op, color, marker in (("soft", "#1f77b4", "o"), ("release", "#d62728", "s")):
            sel = [r for r in rows if r["op"] == op and r["measured"] >= 0]
            m = np.array([r["measured"] - r["release"] + 1 for r in sel])
            p = np.array([(r[key] - r["release"] + 1) if r[key] >= 0 else np.nan for r in sel])
            ok = np.isfinite(p)
            ax.scatter(p[ok], m[ok], s=9, alpha=0.45, color=color, marker=marker,
                       label=f"{'soft cleaning' if op == 'soft' else 'impute + release'} ({ok.sum()})")
            if (~ok).any():
                ax.scatter(np.full((~ok).sum(), 3000.0), m[~ok], s=9, alpha=0.45, color=color, marker="x")
        ax.plot([1, 3000], [1, 3000], color="0.3", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.8, 4000); ax.set_ylim(0.8, 2000)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("predicted frames after onset of learning (+1)")
        ax.legend(fontsize=8, loc="upper left", frameon=False)
    axes[0].set_ylabel("measured frames (+1)")
    axes[1].text(3000, 1.2, "× = predicted never", ha="right", fontsize=8)
    fig.suptitle("Synthetic: absorption time of the implemented estimator (contrast ≥ 10σ, 10 seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "fig_absorption_law.png", dpi=160)
    fig.savefig(RES / "fig_absorption_law.pdf")


if __name__ == "__main__":
    main()


def leverage_regime() -> None:
    """Accuracy of the leverage law alone where no crossing happened by absorption time."""
    rows = [r for r in load() if r["contrast"] >= 10 and r["measured"] >= 0
            and not (0 <= r["measured_cross"] <= r["measured"] + 1)]
    lines = [f"\nleverage-dominated runs (no crossing by absorption), n={len(rows)}:"]
    for op in ("soft", "release"):
        sel = [r for r in rows if r["op"] == op]
        m = np.array([r["measured"] - r["release"] for r in sel], float)
        p = np.array([r["pred_lev"] - r["release"] for r in sel], float)
        ratio = p / np.maximum(m, 1)
        med, lo, hi = boot_median(ratio)
        lines.append(f"  {op:7s} n={len(sel):4d}  predicted/measured median {med:.3f} [{lo:.3f}, {hi:.3f}], "
                     f"IQR [{np.percentile(ratio, 25):.2f}, {np.percentile(ratio, 75):.2f}]")
    text = "\n".join(lines)
    with open(RES / "analysis.txt", "a") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    leverage_regime()
