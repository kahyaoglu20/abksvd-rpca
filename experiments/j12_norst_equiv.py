"""J12 §2: the operator form of NORST's CGLS step against the archived dense-form masks.

Compares, frame by frame over the temporal ROI, the masks of two NORST runs at the same grid
budget (pixel disagreement), and scores both with the official CDnet rules (native rule).

    python experiments/j12_norst_equiv.py --dataset <cdnet>/dataset \
        --dense <cdnet>/baselines/norst_native --operator <cdnet>/norst_op20k/norst_native \
        --out experiments/results/j12/norst_equiv.json

Pass (declared in J12 §2 before the runs): disagreement <= 0.1 % of all ROI pixels and the IOM
F-measure within 0.005 of the dense form's.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--operator", required=True)
    ap.add_argument("--categories", nargs="*", default=["intermittentObjectMotion"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows, cms = {}, {"dense": {}, "operator": {}}
    tot_px = tot_diff = 0
    for v in cdnet.list_videos(args.dataset, args.categories):
        key = f"{v.category}/{v.name}"
        dd = pathlib.Path(args.dense) / v.category / v.name
        od = pathlib.Path(args.operator) / v.category / v.name
        diff = px = 0
        frames_differing = 0
        cm = {"dense": np.zeros(5, np.int64), "operator": np.zeros(5, np.int64)}
        for i in range(v.first, v.last + 1):
            a = cdnet.as_binary(cdnet._read_png(str(dd / f"bin{i:06d}.png"))) == 255
            b = cdnet.as_binary(cdnet._read_png(str(od / f"bin{i:06d}.png"))) == 255
            g = cdnet._read_png(v.gt_file(i))
            n = int(np.count_nonzero(a != b))
            diff += n
            px += a.size
            frames_differing += n > 0
            cm["dense"] += cdnet.confusion(a, g)
            cm["operator"] += cdnet.confusion(b, g)
        for k in cm:
            cms[k][(v.category, v.name)] = cm[k]
        rows[key] = {"pixels": px, "disagree": diff, "disagree_pct": 100.0 * diff / px,
                     "frames": v.last - v.first + 1, "frames_differing": int(frames_differing),
                     "F_dense": cdnet.metrics(cm["dense"])["fmeasure"],
                     "F_operator": cdnet.metrics(cm["operator"])["fmeasure"]}
        tot_px += px
        tot_diff += diff
        print(key, json.dumps(rows[key]))
    sd, so = cdnet.summarise(cms["dense"]), cdnet.summarise(cms["operator"])
    out = {"videos": rows, "disagree_pct": 100.0 * tot_diff / tot_px,
           "category_F_dense": {c: m["fmeasure"] for c, m in sd["categories"].items()},
           "category_F_operator": {c: m["fmeasure"] for c, m in so["categories"].items()}}
    dF = max(abs(out["category_F_dense"][c] - out["category_F_operator"][c]) for c in out["category_F_dense"])
    out["max_abs_dF"] = dF
    out["pass"] = bool(out["disagree_pct"] <= 0.1 and dF <= 0.005)
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("disagree_pct", "category_F_dense", "category_F_operator",
                                           "max_abs_dF", "pass")}, indent=2))


if __name__ == "__main__":
    main()
