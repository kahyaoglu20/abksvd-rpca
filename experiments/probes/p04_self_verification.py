"""P04 (exploratory): can the background model verify its own protected regions?

For every protected track (sampled every 10 frames inside the temporal ROI)
log the outline contrast across the box border in the *frame* and in the
*model* (in noise units), the illumination test, and the ground-truth make-up
of the box. A real stopped object has its outline in the frame and not in the
model (it was never learned); a protected ghost has it the other way round.
If the two classes separate, the outline test is a free verifier with
measurable error rates (α: real objects rejected, β: errors confirmed).

    python experiments/probes/p04_self_verification.py <cdnet>/dataset --out experiments/results/p04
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

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.config import Config  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from abksvd.pipeline.background import _is_illumination, _outline_step  # noqa: E402
from abksvd.pipeline.engine import Pipeline  # noqa: E402
from abksvd.types import TrackState  # noqa: E402

VIDEOS = ("parking", "tramstop", "abandonedBox", "sofa", "office")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results" / "p04"))
    ap.add_argument("--every", type=int, default=10)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in (x for x in cdnet.list_videos(args.dataset) if x.name in VIDEOS):
        src = json.dumps(os.path.join(v.path, "input").replace("\\", "/"))
        cfg = Config.load(None, ['source.kind="images"', f'source.params={{path={src}, pattern="in*.jpg", fps=30.0}}',
                                 "realtime=false", 'device.profile="generic"'])
        pipe, source = Pipeline.from_config(cfg)
        pipe.governor.pin(0)
        limit = pipe.background.config.protect_still_s
        for frame in source:
            i = frame.index + 1
            views = pipe.tracker.views()          # the tracks whose boxes this frame protects
            pipe.process(frame)
            if i < v.first or i % args.every:
                continue
            st = pipe.background._last
            if st is None or st.phase != "tracking":
                continue
            gt = np.asarray(Image.open(v.gt_file(i)))
            f, (gh, gw) = st.factor, st.grid
            for tr in views:
                if tr.state not in (TrackState.CONFIRMED, TrackState.COASTING):
                    continue
                protected = tr.verified or (tr.moved and tr.verified is None and tr.still_s < limit)
                if not protected:
                    continue
                x0, y0, x1, y1 = tr.bbox
                c0, c1 = max(int(x0 / f) - 1, 0), min(int(math.ceil(x1 / f)) + 1, gw)
                r0, r1 = max(int(y0 / f) - 1, 0), min(int(math.ceil(y1 / f)) + 1, gh)
                if c1 - c0 < 4 or r1 - r0 < 4:
                    continue
                b, x, e = (a[r0:r1, c0:c1] for a in (st.background, st.signal, st.residual))
                box = gt[max(int(y0), 0):max(int(y1), 1), max(int(x0), 0):max(int(x1), 1)]
                scored = box[(box <= 50) | (box == 255)]
                rows.append({"video": v.name, "frame": i, "track": tr.id, "still_s": round(tr.still_s, 2),
                             "age_s": round(tr.age_s, 2), "step_frame": _outline_step(x) / st.sigma,
                             "step_model": _outline_step(b) / st.sigma,
                             "illumination": int(_is_illumination(x, b, e, st.sigma)),
                             "gt_scored": int(scored.size),
                             "gt_motion": float(np.mean(scored == 255)) if scored.size else float("nan"),
                             "gt_static": float(np.mean(scored <= 50)) if scored.size else float("nan")})
        pipe.close()
        print(f"{v.name}: {sum(r['video'] == v.name for r in rows)} protected-track samples", flush=True)
    with open(out / "samples.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
