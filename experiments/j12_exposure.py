"""J12 §4, diagnostic (post hoc, after E16 was scored): camera exposure and protection on SBM-RGBD.

Detector-only protection lost on IntermittentMotion/Shelves. This measures (1) the mean grey level
of a background patch that nothing occludes (the top right of the shelves, rows 20-119, columns
560-629), frame by frame, which shows the camera's automatic exposure, and (2) the false positives
of each variant on every labelled frame. Nothing is tuned; the patch was chosen by looking at the
frames, before computing either series.

    python experiments/j12_exposure.py --root <sbmrgbd> --out experiments/results/j12/sbmrgbd/exposure_shelves.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from PIL import Image

PATCH = (20, 120, 560, 630)          # rows y0:y1, columns x0:x1, on the 640 x 480 frame
VARIANTS = ("OFFlog", "V2log", "DONLY")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--video", default="IntermittentMotion/Shelves")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    vdir = root / "dataset" / args.video
    first, last = (int(x) for x in (vdir / "temporalROI.txt").read_text().split()[:2])
    y0, y1, x0, x1 = PATCH
    grey = {}
    for p in sorted((vdir / "input").glob("in*.png")):
        a = np.asarray(Image.open(p).convert("L"), dtype=np.float64)
        grey[int(p.stem[2:])] = round(float(a[y0:y1, x0:x1].mean()), 2)
    fp = {v: {} for v in VARIANTS}
    for i in range(first, last + 1):
        g = np.asarray(Image.open(vdir / "groundtruth" / f"gt{i:06d}.png"))
        if (g == 170).all():
            continue
        neg = g <= 50
        for v in VARIANTS:
            b = np.asarray(Image.open(root / "runs" / f"j11_{v}" / args.video / f"bin{i:06d}.png")) == 255
            fp[v][i] = int((b & neg).sum())
    warm = [grey[i] for i in grey if i < first]
    out = {"video": args.video, "patch_rows_cols": PATCH, "grey": grey, "fp_per_labelled_frame": fp,
           "summary": {"grey_before_roi_median": float(np.median(warm)), "grey_min": min(grey.values()),
                       "grey_max": max(grey.values()),
                       "fp_total": {v: int(sum(d.values())) for v, d in fp.items()}}}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
