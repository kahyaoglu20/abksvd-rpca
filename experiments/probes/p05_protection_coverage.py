"""P05 (J1, diagnostic): how much of each stopped object does the loop protect, and at what cost?

Per frame in the temporal ROI, with the protection boxes the engine uses on
that frame (same rule as ``Pipeline.process``; margin ``protect_margin``):

* coverage   — share of ground-truth motion pixels with foreground age ≥ 3 s
               (stopped objects) that lie inside the protection mask;
* false protection — protected pixels that are ground-truth static (≤ 50);
* lock-in FP — false-protected pixels that the detector also reports (the
               false positives the protection itself keeps alive).

Coverage does not depend on detection quality, so it separates the loop's
share of the retention gap from the front-end's.

    python experiments/probes/p05_protection_coverage.py <cdnet>/dataset --config real|noexpiry|nomotionreq|both|oracle
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from abksvd.config import Config  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from abksvd.pipeline.engine import Pipeline  # noqa: E402
from abksvd.types import TrackState  # noqa: E402
from cdnet_run import oracle_boxes  # noqa: E402

CONFIGS = {
    "real": [],
    "noexpiry": ["background.protect_still_s=1e9"],
    "nomotionreq": ["background.protect_requires_motion=false"],
    "both": ["background.protect_still_s=1e9", "background.protect_requires_motion=false"],
    "oracle": ["background.protect_still_s=1e9"],
}
OLD_S = 3.0


def box_mask(boxes, shape, margin: float) -> np.ndarray:
    h, w = shape
    m = np.zeros(shape, bool)
    for x0, y0, x1, y1 in boxes:
        px, py = margin * (x1 - x0), margin * (y1 - y0)
        c0, c1 = int(max(x0 - px, 0)), int(min(np.ceil(x1 + px), w))
        r0, r1 = int(max(y0 - py, 0)), int(min(np.ceil(y1 + py), h))
        if c1 > c0 and r1 > r0:
            m[r0:r1, c0:c1] = True
    return m


def run(video: cdnet.Video, config: str, fps: float = 30.0) -> dict:
    src = json.dumps(os.path.join(video.path, "input").replace("\\", "/"))
    cfg = Config.load(None, ['source.kind="images"', f'source.params={{path={src}, pattern="in*.jpg", fps={fps}}}',
                             "realtime=false", 'device.profile="generic"', *CONFIGS[config]])
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    pipe.capture_layers = True
    oracle = oracle_boxes(video) if config == "oracle" else None
    if oracle:
        pipe.protect_override = oracle
    bg = pipe.background.config
    acc = {"old_fg": 0, "covered": 0, "protected": 0, "false_protected": 0, "lockin_fp": 0, "fp_total": 0}
    age = None
    for frame in source:
        i = frame.index + 1
        if i > video.last:
            break
        views = pipe.tracker.views()
        if oracle:
            boxes = oracle(frame)
        else:
            boxes = [tr.bbox for tr in views if tr.state in (TrackState.CONFIRMED, TrackState.COASTING)
                     and (tr.verified or ((tr.moved or not bg.protect_requires_motion)
                                          and tr.verified is None and tr.still_s < bg.protect_still_s))]
        res = pipe.process(frame)
        g = cdnet._read_png(video.gt_file(i))
        g = g[..., 0] if g.ndim == 3 else g
        age = np.zeros(g.shape, np.int64) if age is None else age
        age = np.where(g == cdnet.MOTION, age + 1, 0)
        if i < video.first:
            continue
        prot = box_mask(boxes, g.shape, bg.protect_margin)
        old = age >= OLD_S * fps
        static = g <= cdnet.SHADOW
        det = cdnet.upsample_mask(res.layers["foreground"] > 0, pipe.background.factor, g.shape)
        acc["old_fg"] += int(old.sum())
        acc["covered"] += int((old & prot).sum())
        acc["protected"] += int(prot.sum())
        acc["false_protected"] += int((prot & static).sum())
        acc["lockin_fp"] += int((prot & static & det).sum())
        acc["fp_total"] += int((static & det).sum())
    pipe.close()
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results" / "p05"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for v in cdnet.list_videos(args.dataset, ["intermittentObjectMotion"]):
        res[v.name] = run(v, args.config)
        a = res[v.name]
        print(f"{args.config:12s} {v.name:15s} coverage {a['covered'] / max(a['old_fg'], 1):.3f}  "
              f"lock-in share of FP {a['lockin_fp'] / max(a['fp_total'], 1):.3f}", flush=True)
    (out / f"{args.config}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
