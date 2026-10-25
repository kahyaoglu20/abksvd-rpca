"""P08: how long does a confirmed track stand still before the verifier decides? (frozen method V2)

For every frame of the six IOM videos, the largest stillness time of a confirmed (or coasting)
track that the verifier has not yet judged. If it stays far below T_p, the expiry never binds.

    python experiments/probes/p08_verifier_latency.py <cdnet>/dataset <yolov10s.onnx>
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.config import Config  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from abksvd.pipeline.engine import Pipeline  # noqa: E402
from abksvd.types import TrackState  # noqa: E402


def one(args):
    video, model = args
    src = json.dumps(os.path.join(video.path, "input").replace("\\", "/"))
    cfg = Config.load(str(ROOT / "code" / "abksvd-rpca" / "configs" / "paper_verifier.toml"),
                      ['source.kind="images"', f'source.params={{path={src}, pattern="in*.jpg", fps=30.0}}',
                       f"ai.model.params.path={json.dumps(model)}", "background.protect_requires_motion=false"])
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    longest, frames = 0.0, 0
    for frame in source:
        pipe.process(frame)
        frames += 1
        for tr in pipe.tracker.views():
            if tr.state in (TrackState.CONFIRMED, TrackState.COASTING) and tr.verified is None:
                longest = max(longest, tr.still_s)
    pipe.close()
    return video.name, longest, frames


def main() -> None:
    dataset, model = sys.argv[1], sys.argv[2]
    videos = cdnet.list_videos(dataset, ["intermittentObjectMotion"])
    with Pool(len(videos)) as pool:
        res = pool.map(one, [(v, model) for v in videos])
    out = ROOT / "experiments" / "results" / "p08"
    out.mkdir(parents=True, exist_ok=True)
    data = {name: {"longest_unverified_still_s": round(s, 2), "frames": n} for name, s, n in res}
    (out / "latency.json").write_text(json.dumps(data, indent=1))
    print(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
