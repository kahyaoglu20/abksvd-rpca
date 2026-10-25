"""J4 E7-policy analysis — the selection protocol declared before the runs, applied mechanically.

1. Admissibility: a variant is inadmissible if it is worse than V0 on the development split
   (paired one-sided Wilcoxon signed-rank over the 25 per-video F values, alternative "less",
   alpha = 0.05).
2. Leave-one-video-out on IOM among admissible variants: for each IOM video, the variant with
   the best mean F on the other five is scored on the held-out video; the reported IOM result
   is the mean of the six held-out scores.
All variants' raw per-category numbers are printed as well.

    python experiments/j4_policy_analyse.py
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402

RES = HERE / "results" / "j4_policy"
DEV = ("baseline", "dynamicBackground", "cameraJitter", "shadow", "thermal")
IOM = "intermittentObjectMotion"
ORDER = ("V0", "V4", "V1", "V2", "V3")


def main() -> None:
    F: dict[str, dict[tuple[str, str], float]] = {}
    for r in csv.DictReader(open(RES / "raw.csv")):
        cm = np.array([int(r[k]) for k in ("TP", "FP", "FN", "TN", "SE")])
        F.setdefault(r["variant"], {})[(r["category"], r["video"])] = cdnet.metrics(cm)["fmeasure"]
    out = []
    say = out.append
    say("per-category mean F (development categories, development mean, IOM):")
    for v in ORDER:
        cats = {c: np.mean([f for (cat, _), f in F[v].items() if cat == c]) for c in (*DEV, IOM)}
        say(f"  {v}: " + " ".join(f"{c[:8]} {cats[c]:.3f}" for c in DEV) +
            f" | dev mean {np.mean([cats[c] for c in DEV]):.4f} | IOM {cats[IOM]:.4f}")
    dev_keys = sorted(k for k in F["V0"] if k[0] in DEV)
    iom_keys = sorted(k for k in F["V0"] if k[0] == IOM)
    say("\nadmissibility vs V0 on the development split (one-sided Wilcoxon, variant worse?):")
    admissible = ["V0"]
    for v in ORDER[1:]:
        d = np.array([F[v][k] - F["V0"][k] for k in dev_keys])
        p = wilcoxon(d, alternative="less").pvalue if np.any(d != 0) else 1.0
        ok = p >= 0.05
        admissible += [v] if ok else []
        say(f"  {v}: median paired diff {np.median(d):+.4f}, mean {d.mean():+.4f}, p = {p:.4f} -> "
            f"{'admissible' if ok else 'INADMISSIBLE'}")
    say(f"\nleave-one-video-out on IOM among {admissible}:")
    held = []
    for k in iom_keys:
        rest = [x for x in iom_keys if x != k]
        best = max(admissible, key=lambda v: np.mean([F[v][x] for x in rest]))
        held.append(F[best][k])
        say(f"  held out {k[1]:15s} -> chosen {best} (mean on others {np.mean([F[best][x] for x in rest]):.3f}), "
            f"held-out F {F[best][k]:.3f}")
    say(f"LOVO IOM F (reported): {np.mean(held):.4f}   [V0 on IOM: {np.mean([F['V0'][k] for k in iom_keys]):.4f}]")
    say("\nper-video IOM F: " + "  ".join(f"{k[1]}: " + "/".join(f"{F[v][k]:.3f}" for v in ORDER) for k in iom_keys)
        + f"   (order {'/'.join(ORDER)})")
    text = "\n".join(out)
    (RES / "analysis.txt").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
