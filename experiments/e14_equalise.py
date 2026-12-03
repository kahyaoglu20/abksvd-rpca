"""E14 (J11 §3.9): score baseline masks with the post-processing of abksvd's front end.

A baseline mask on disk is the method's grid mask upsampled to sensor pixels by nearest
neighbour with the border replicated (``run_baseline.m``, ``upsample``). Taking every f-th pixel
from the top-left recovers the grid mask exactly (checked on every frame: the re-upsampled raw
mask must equal the file). The detector's 5x5 majority filter (``abksvd.detect.components.majority``,
the operator of ``detect.median = 5``) is applied on that grid and the result upsampled again.

    python experiments/e14_equalise.py --masks <run root>/<method>_native [<root 2> ...] --cells 20000 \
        --dataset <cdnet>/dataset --out experiments/results/e14/<tag>_<method> [--categories ...]

With several mask roots (E14(b): the development masks of the tuning run and the IOM masks of the
selected sparsity weight), each video is read from the first root that holds it.

Writes ``raw_cm.csv`` (no post-processing; must equal the archived cm.csv where one exists) and
``post_cm.csv`` (majority 5x5), both in the format of ``cdnet_run.py``.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.detect.components import majority  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402

MEDIAN = 5


def one(args):
    video, roots, cells = args
    held = [pathlib.Path(r) / video.category / video.name for r in roots]
    held = [d for d in held if d.is_dir()]
    assert held, f"no mask root holds {video.category}/{video.name}"
    vdir = held[0]
    raw = np.zeros(5, np.int64)
    post = np.zeros(5, np.int64)
    roundtrip_bad = 0
    f = None
    for i in range(video.first, video.last + 1):
        m = cdnet.as_binary(cdnet._read_png(str(vdir / f"bin{i:06d}.png"))) == 255
        g = cdnet._read_png(video.gt_file(i))
        if f is None:
            H, W = m.shape
            f = max(1, math.ceil(math.sqrt(H * W / cells)))
            h, w = H // f, W // f
        grid = m[0:h * f:f, 0:w * f:f]
        if not np.array_equal(cdnet.upsample_mask(grid, f, m.shape), m):
            roundtrip_bad += 1
        raw += cdnet.confusion(np.where(m, 255, 0).astype(np.uint8), g)
        pm = cdnet.upsample_mask(majority(grid, MEDIAN), f, m.shape)
        post += cdnet.confusion(np.where(pm, 255, 0).astype(np.uint8), g)
    return video.category, video.name, raw, post, roundtrip_bad, f


def write(path: pathlib.Path, cms: dict) -> None:
    s = cdnet.summarise(cms)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "video", "TP", "FP", "FN", "TN", "SE", *cdnet.METRICS])
        for (c, name), cm in cms.items():
            m = s["videos"][(c, name)]
            w.writerow([c, name, *cm.tolist(), *(f"{m[k]:.10f}" for k in cdnet.METRICS)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", nargs="+", required=True)
    ap.add_argument("--cells", type=int, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = cdnet.list_videos(args.dataset, args.categories)
    with Pool(args.workers) as pool:
        res = pool.map(one, [(v, args.masks, args.cells) for v in videos])
    raw = {(c, n): r for c, n, r, _, _, _ in res}
    post = {(c, n): p for c, n, _, p, _, _ in res}
    write(out / "raw_cm.csv", raw)
    write(out / "post_cm.csv", post)
    check = {"roundtrip_bad_frames": int(sum(b for *_, b, _ in res)), "videos": len(res),
             "factors": sorted({int(f) for *_, f in res})}
    a = {}
    for root in args.masks:
        arch = pathlib.Path(root) / "cm.csv"
        if arch.exists():
            for r in csv.DictReader(open(arch)):
                a.setdefault((r["category"], r["video"]), [int(r[k]) for k in ("TP", "FP", "FN", "TN", "SE")])
    if a:
        check["raw_equals_archived_cm"] = all(a.get(k) == v.tolist() for k, v in raw.items() if k in a)
        check["archived_videos_compared"] = sum(k in a for k in raw)
    check["mask_roots"] = list(args.masks)
    (out / "check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check))


if __name__ == "__main__":
    main()
