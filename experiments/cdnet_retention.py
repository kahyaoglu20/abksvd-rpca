"""Retention curves R(Δ) and ghost curves on CDnet runs (E9).

Recall by foreground age isolates absorption (stopped objects grow old);
false-positive rate by time since departure isolates ghosts. Both come from
the ground truth alone (``abksvd.eval.cdnet.age_profile``).

    python experiments/cdnet_retention.py --dataset <cdnet>/dataset --runs <runs root> \
        --tags full_v1_feedback_off full_v1_feedback_on --categories intermittentObjectMotion
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--categories", nargs="*", default=["intermittentObjectMotion"])
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results" / "e09_retention"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = cdnet.list_videos(args.dataset, args.categories)
    rows, totals = [], {}
    for tag in args.tags:
        agg = None
        for v in videos:
            prof = cdnet.age_profile(v, str(pathlib.Path(args.runs) / tag / v.category / v.name), args.fps)
            edges = prof["edges_s"]
            for b in range(len(edges) - 1):
                rows.append({"tag": tag, "category": v.category, "video": v.name, "age_lo_s": edges[b],
                             "age_hi_s": edges[b + 1], **{k: int(prof[k][b]) for k in ("tp", "fn", "fp", "tn")}})
            agg = {k: prof[k].copy() for k in ("tp", "fn", "fp", "tn")} if agg is None else \
                {k: agg[k] + prof[k] for k in agg}
            print(f"{tag} {v.category}/{v.name} done", flush=True)
        totals[tag] = (edges, agg)
    with open(out / "age_profiles.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = []
    for tag, (edges, a) in totals.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            rec = a["tp"] / (a["tp"] + a["fn"])
            fpr = a["fp"] / (a["fp"] + a["tn"])
        lines.append(f"{tag}: pooled over {len(videos)} videos")
        for b in range(len(edges) - 1):
            lines.append(f"  age/since {edges[b]:>5g}-{edges[b + 1]:<5g} s   recall {rec[b]:.3f} "
                         f"(n={a['tp'][b] + a['fn'][b]:>9d})   ghost FPR {fpr[b]:.4f} (n={a['fp'][b] + a['tn'][b]:>9d})")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot(totals, out)


def plot(totals, out: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for tag, (edges, a) in totals.items():
        x = np.arange(len(edges) - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            axes[0].plot(x, a["tp"] / (a["tp"] + a["fn"]), marker="o", label=tag)
            axes[1].plot(x, a["fp"] / (a["fp"] + a["tn"]), marker="o", label=tag)
        labels = [f"{edges[i]:g}–{edges[i + 1]:g}" for i in range(len(edges) - 1)]
    for ax, ttl, yl in ((axes[0], "Retention: recall vs foreground age", "recall"),
                        (axes[1], "Ghosts: FP rate vs time since departure", "false-positive rate")):
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("seconds (30 fps assumed)")
        ax.set_ylabel(yl)
        ax.set_title(ttl, fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Real data: CDnet 2014", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_retention.png", dpi=160)
    fig.savefig(out / "fig_retention.pdf")


if __name__ == "__main__":
    main()
