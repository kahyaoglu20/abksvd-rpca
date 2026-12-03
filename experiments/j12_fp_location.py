"""J12 §3, diagnostic (post hoc, after E15 was scored): where the false positives lie on LASIESTA.

Each false-positive pixel of the scored frames is classed by its distance to the frame's
ground-truth foreground (255 or 170): within 8 pixels (object border, cast shadow, halo), within
8-24 pixels (shadow, reflection), or farther (noise, ghost, background change). Nothing is tuned.

    python experiments/j12_fp_location.py --root <lasiesta> --out experiments/results/j12/lasiesta/fp_location.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402

METHODS = {"OFFlog": "runs/j11_OFFlog", "V2log": "runs/j11_V2log", "DONLY": "runs/j11_DONLY",
           "orpca_eq": "baselines/80000post/orpca", "incpcp_eq": "baselines/80000post/incpcp",
           "norst_eq": "baselines/80000post/norst"}
RINGS = (8, 24)


def one(args):
    video, root = args
    out = {m: np.zeros(4, np.int64) for m in METHODS}         # near, mid, far, total negatives scored
    for i in range(video.first, video.last + 1):
        g = cdnet._read_png(video.gt_file(i))
        fg = g >= cdnet.UNKNOWN
        dist = ndimage.distance_transform_edt(~fg) if fg.any() else np.full(g.shape, np.inf)
        neg = g <= cdnet.SHADOW
        near, mid = neg & (dist <= RINGS[0]), neg & (dist > RINGS[0]) & (dist <= RINGS[1])
        far = neg & (dist > RINGS[1])
        for m, rel in METHODS.items():
            b = cdnet.as_binary(cdnet._read_png(str(pathlib.Path(root) / rel / video.category / video.name /
                                                    f"bin{i:06d}.png"))) == 255
            out[m] += [int((b & near).sum()), int((b & mid).sum()), int((b & far).sum()), int(neg.sum())]
    return video.name, {m: v.tolist() for m, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ds = pathlib.Path(args.root) / "dataset"
    videos = cdnet.list_videos(str(ds), sorted(p.name for p in ds.iterdir() if p.is_dir()))
    with Pool(8) as pool:
        res = dict(pool.map(one, [(v, args.root) for v in videos]))
    tot = {m: np.sum([res[v][m] for v in res], axis=0) for m in METHODS}
    summary = {m: {"fp": int(t[:3].sum()), "near_share": float(t[0] / t[:3].sum()),
                   "mid_share": float(t[1] / t[:3].sum()), "far_share": float(t[2] / t[:3].sum()),
                   "fpr": float(t[:3].sum() / t[3])} for m, t in tot.items()}
    pathlib.Path(args.out).write_text(json.dumps({"rings_px": RINGS, "summary": summary, "per_video": res}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
