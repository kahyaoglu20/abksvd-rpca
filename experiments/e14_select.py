"""E14(b) (J11 §3.9): re-select the sparsity weights of OR-PCA and incPCP at <= 80 000 cells, with
the detector's 5x5 majority filter applied to their grid masks, under the J3 rule.

Rule (J03 amendments 3-4, unchanged): best development mean F (25 videos, official averaging);
ties within 0.005 go to the smaller lambda; if the base grid (0.01, 0.02, 0.04, 0.08) selects its
top edge, the grid is extended by doubling (0.16, 0.32, 0.64), stopping at the first value that
does not beat the best so far by more than 0.005. Scores are those after the majority filter.

    python experiments/e14_select.py --tune <cdnet>/tune80k --dataset <cdnet>/dataset [--fix-paths]

Writes experiments/results/e14/selection.json (per lambda: development F after the filter and raw;
the selection; any grid value the rule still needs).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code" / "abksvd-rpca" / "src"))
import e14_equalise as eq  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402

DEV = ("baseline", "dynamicBackground", "cameraJitter", "shadow", "thermal")
GRID = (0.01, 0.02, 0.04, 0.08)
EXTENSION = (0.16, 0.32, 0.64)
TIE = 0.005
CELLS = 80000


def fix_paths(tune: pathlib.Path) -> list[str]:
    """Move <parent>/tune80k${method}_lam<λ>/<m>_* to <tune>/<m>_lam<λ>/ (see e14_queue.sh)."""
    moved = []
    for bad in sorted(tune.parent.glob(tune.name + "${method}_lam*")):
        lam = bad.name.split("_lam", 1)[1]
        for sub in sorted(bad.iterdir()):
            method = sub.name.split("_", 1)[0]
            dst = tune / f"{method}_lam{lam}" / sub.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            assert not dst.exists(), dst
            shutil.move(str(sub), str(dst))
            moved.append(f"{sub} -> {dst}")
        bad.rmdir()
    return moved


def dev_scores(native: pathlib.Path, videos, workers: int) -> tuple[float, float] | None:
    for v in videos:
        if not (native / v.category / v.name / f"bin{v.last:06d}.png").exists():
            return None
    with Pool(workers) as pool:
        res = pool.map(eq.one, [(v, [str(native)], CELLS) for v in videos])
    raw = {(c, n): r for c, n, r, _, _, _ in res}
    post = {(c, n): p for c, n, _, p, _, _ in res}
    assert sum(b for *_, b, _ in res) == 0, "grid round trip failed"

    def mean_f(cms):
        per = {}
        for (c, _), cm in cms.items():
            tp, fp, fn = float(cm[0]), float(cm[1]), float(cm[2])
            per.setdefault(c, []).append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        return float(np.mean([np.mean(per[c]) for c in DEV]))
    return mean_f(post), mean_f(raw)


def select(scores: dict[float, float]) -> float:
    best = max(scores.values())
    return min(lam for lam, f in scores.items() if f >= best - TIE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--fix-paths", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    tune = pathlib.Path(args.tune)
    out_dir = HERE / "results" / "e14"
    out_dir.mkdir(parents=True, exist_ok=True)
    moved = fix_paths(tune) if args.fix_paths else []
    videos = cdnet.list_videos(args.dataset, list(DEV))
    assert len(videos) == 25
    out = {"rule": "J3 (J03 amendments 3-4) on the development split, scores after the 5x5 majority filter",
           "cells": CELLS, "moved": moved}
    for method in ("orpca", "incpcp"):
        post, raw = {}, {}
        for lam in (*GRID, *EXTENSION):
            native = tune / f"{method}_lam{lam:g}" / f"{method}_native"
            if not native.exists():
                continue
            s = dev_scores(native, videos, args.workers)
            if s is not None:
                post[lam], raw[lam] = s
        need = [lam for lam in GRID if lam not in post]
        evaluated = {lam: post[lam] for lam in GRID if lam in post}
        if not need:
            sel = select(evaluated)
            if sel == GRID[-1]:
                for lam in EXTENSION:
                    if lam not in post:
                        need.append(lam)
                        break
                    gain = post[lam] - max(evaluated.values())
                    evaluated[lam] = post[lam]
                    if gain <= TIE:
                        break
        out[method] = {"dev_F_post": {f"{k:g}": v for k, v in sorted(post.items())},
                       "dev_F_raw": {f"{k:g}": v for k, v in sorted(raw.items())},
                       "evaluated_by_rule": [f"{k:g}" for k in sorted(evaluated)],
                       "selected": select(evaluated) if not need else None, "needs": need}
    (out_dir / "selection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
