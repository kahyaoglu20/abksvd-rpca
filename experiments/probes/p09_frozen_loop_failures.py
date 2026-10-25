"""P09 (diagnostic): where does the frozen verified loop V2 fail on IOM?

P05's accounting under the frozen method (configs/paper_verifier.toml, no motion requirement).
Per frame in the temporal ROI, with the protection boxes the engine uses on that frame:

* coverage    — share of ground-truth motion pixels with foreground age >= 3 s (stopped
                objects) inside the protection mask;
* rejected    — share of those pixels inside the box of a track the verifier rejected;
* lock-in FP  — detected pixels that are ground-truth static (<= 50) and lie inside the
                protection mask, as a share of all detected static pixels (false positives).

    python experiments/probes/p09_frozen_loop_failures.py <cdnet>/dataset <yolov10s.onnx>
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "probes"))
from abksvd.config import Config  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from abksvd.pipeline.engine import Pipeline  # noqa: E402
from abksvd.types import TrackState  # noqa: E402
from p05_protection_coverage import OLD_S, box_mask  # noqa: E402


def one(args):
    video, model, fps = args
    src = json.dumps(os.path.join(video.path, "input").replace("\\", "/"))
    cfg = Config.load(str(ROOT / "code" / "abksvd-rpca" / "configs" / "paper_verifier.toml"),
                      ['source.kind="images"', f'source.params={{path={src}, pattern="in*.jpg", fps={fps}}}',
                       f"ai.model.params.path={json.dumps(model)}", "background.protect_requires_motion=false"])
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    pipe.capture_layers = True
    bg = pipe.background.config
    acc = {"old_fg": 0, "covered": 0, "rejected": 0, "lockin_fp": 0, "fp_total": 0}
    age = None
    for frame in source:
        i = frame.index + 1
        if i > video.last:
            break
        every = pipe.tracker.views(include_rejected=True)
        views = [tr for tr in every if tr.state in (TrackState.CONFIRMED, TrackState.COASTING)]
        # same rule as Pipeline.process
        boxes = [tr.bbox for tr in views
                 if tr.verified or ((tr.moved or not bg.protect_requires_motion) and tr.verified is None
                                    and tr.still_s < bg.protect_still_s)]
        rejected = [tr.bbox for tr in every if tr.verified is False]   # any state, REJECTED included
        res = pipe.process(frame)
        g = cdnet._read_png(video.gt_file(i))
        g = g[..., 0] if g.ndim == 3 else g
        age = np.zeros(g.shape, np.int64) if age is None else age
        age = np.where(g == cdnet.MOTION, age + 1, 0)
        if i < video.first:
            continue
        prot = box_mask(boxes, g.shape, bg.protect_margin)
        rej = box_mask(rejected, g.shape, 0.0)
        old = age >= OLD_S * fps
        static = g <= cdnet.SHADOW
        det = cdnet.upsample_mask(res.layers["foreground"] > 0, pipe.background.factor, g.shape)
        acc["old_fg"] += int(old.sum())
        acc["covered"] += int((old & prot).sum())
        acc["rejected"] += int((old & rej).sum())
        acc["lockin_fp"] += int((prot & static & det).sum())
        acc["fp_total"] += int((static & det).sum())
    pipe.close()
    return video.name, acc


def main() -> None:
    dataset, model = sys.argv[1], sys.argv[2]
    videos = cdnet.list_videos(dataset, ["intermittentObjectMotion"])
    with Pool(len(videos)) as pool:
        res = dict(pool.map(one, [(v, model, 30.0) for v in videos]))
    out = ROOT / "experiments" / "results" / "p09"
    out.mkdir(parents=True, exist_ok=True)
    for name, a in res.items():
        a["coverage"] = round(a["covered"] / max(a["old_fg"], 1), 3)
        a["rejected_share"] = round(a["rejected"] / max(a["old_fg"], 1), 3)
        a["lockin_share_of_fp"] = round(a["lockin_fp"] / max(a["fp_total"], 1), 3)
    (out / "failures.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
