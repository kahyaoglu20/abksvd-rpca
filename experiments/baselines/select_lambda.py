"""J03 amendments 3-4: select lambda for OR-PCA and incPCP on the development split.

Rule (declared before the runs): the lambda with the best development mean F (25 videos, native
rule, official averaging: per video, mean per category, mean over the 5 categories); ties within
0.005 go to the smaller lambda. Amendment 4: if the base grid's selection is its top edge, the grid
is extended by doubling (0.16, 0.32, 0.64), stopping at the first value that does not beat the best
so far by more than 0.005; the rule is then applied to every value evaluated.

    python experiments/baselines/select_lambda.py <cdnet>/tune
reads <tune>/<method>_lam<lambda>/<method>_native/cm.csv (from cdnet_run.py --score-only)
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEV = ("baseline", "dynamicBackground", "cameraJitter", "shadow", "thermal")
GRID = (0.01, 0.02, 0.04, 0.08)
EXTENSION = (0.16, 0.32, 0.64)        # amendment 4
TIE = 0.005


def dev_mean_f(cm_csv: pathlib.Path) -> float:
    per_cat: dict[str, list[float]] = {}
    for r in csv.DictReader(open(cm_csv)):
        if r["category"] in DEV:
            per_cat.setdefault(r["category"], []).append(float(r["fmeasure"]))
    n = sum(len(v) for v in per_cat.values())
    assert n == 25, f"{cm_csv}: {n} development videos scored, expected 25"
    return float(np.mean([np.mean(per_cat[c]) for c in DEV]))


def select(scores: dict[float, float]) -> float:
    best = max(scores.values())
    return min(lam for lam, f in scores.items() if f >= best - TIE)


def main() -> None:
    tune = pathlib.Path(sys.argv[1])
    out = {}
    for method in ("orpca", "incpcp"):
        score = lambda lam: dev_mean_f(tune / f"{method}_lam{lam:g}" / f"{method}_native" / "cm.csv")  # noqa: E731
        scores = {lam: score(lam) for lam in GRID}
        extended = select(scores) == GRID[-1]
        if extended:
            for lam in EXTENSION:
                best = max(scores.values())
                scores[lam] = score(lam)
                if scores[lam] <= best + TIE:
                    break
        chosen = select(scores)
        grid = sorted(scores)
        out[method] = {"dev_F": {f"{k:g}": round(v, 6) for k, v in sorted(scores.items())}, "selected": chosen,
                       "extended": extended, "at_grid_edge": chosen in (grid[0], grid[-1])}
        print(method, out[method], flush=True)
    (ROOT / "experiments" / "results" / "b02_lambda_selection.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
