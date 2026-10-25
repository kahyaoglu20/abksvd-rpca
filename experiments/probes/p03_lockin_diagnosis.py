"""P03 (exploratory): why does feedback lock in false positives on CDnet parking / tramstop?

Logs, every 25 frames, the protected tracks (id, still_s, moved, verified,
age) and how much of each protected box lies on ground-truth *static*
pixels. A protected box that sits on static ground truth for a long time is
a locked-in model error.

    python experiments/probes/p03_lockin_diagnosis.py <dataset root> <video> [first last]
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.config import Config  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from abksvd.pipeline.engine import Pipeline  # noqa: E402
from abksvd.types import TrackState  # noqa: E402


def main() -> None:
    ds, name = sys.argv[1], sys.argv[2]
    v = [x for x in cdnet.list_videos(ds) if x.name == name][0]
    src = json.dumps(os.path.join(v.path, "input").replace("\\", "/"))
    cfg = Config.load(None, ['source.kind="images"', f'source.params={{path={src}, pattern="in*.jpg", fps=30.0}}',
                             "realtime=false", 'device.profile="generic"'])
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    limit = pipe.background.config.protect_still_s
    for frame in source:
        i = frame.index + 1
        views = pipe.tracker.views()
        res = pipe.process(frame)
        if i % 50 or i < v.first:
            continue
        gt = np.asarray(Image.open(v.gt_file(i)))
        prot = [tr for tr in views if tr.state in (TrackState.CONFIRMED, TrackState.COASTING)
                and (tr.verified or (tr.moved and tr.verified is None and tr.still_s < limit))]
        parts = []
        for tr in prot:
            x0, y0, x1, y1 = (int(round(c)) for c in tr.bbox)
            box = gt[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
            static = float(np.mean(box <= 50)) if box.size else float("nan")
            motion = float(np.mean(box == 255)) if box.size else float("nan")
            parts.append(f"#{tr.id} age {tr.age_s:5.1f}s still {tr.still_s:5.1f}s static {static:.2f} motion {motion:.2f}")
        print(f"frame {i}: {len(prot)} protected | " + " ; ".join(parts), flush=True)
        if len(sys.argv) > 4 and i > int(sys.argv[4]):
            break


if __name__ == "__main__":
    main()
