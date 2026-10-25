"""Per-frame cost on one idle desktop core (J6, partial): frozen method with and without the verifier.

Runs V0 and V2 sequentially on three IOM videos at 320x240 (parking, sofa, streetLight), one BLAS
thread, one ONNX thread, nothing else running; times ``Pipeline.process`` only (no image decoding or
mask writing), excluding the first 100 frames of each video. MATLAB baselines are timed separately
on the same three videos (``baselines/timing_idle.m``; ``run_baseline`` writes per-frame compute times
for the temporal ROI, on its <= 20 000-cell grid) and merged by ``--merge``.

    python experiments/timing_idle.py --dataset <cdnet>/dataset --model <onnx>
    python experiments/timing_idle.py --merge --grasta <file>... --norst <file>... [--orpca <file>... --incpcp <file>...]
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.config import Config  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from abksvd.pipeline.engine import Pipeline  # noqa: E402

OUT = ROOT / "experiments" / "results" / "timing_idle"
VIDEOS = ("parking", "sofa", "streetLight")


def run(video, cfg_file, extra):
    src = json.dumps(os.path.join(video.path, "input").replace("\\", "/"))
    cfg = Config.load(str(ROOT / "code" / "abksvd-rpca" / "configs" / cfg_file),
                      ['source.kind="images"', f'source.params={{path={src}, pattern="in*.jpg", fps=30.0}}', *extra])
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    ms = []
    for frame in source:
        t0 = time.perf_counter()
        pipe.process(frame)
        ms.append((time.perf_counter() - t0) * 1e3)
    pipe.close()
    return ms[100:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--model")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--grasta", nargs="+")
    ap.add_argument("--norst", nargs="+")
    ap.add_argument("--orpca", nargs="+")
    ap.add_argument("--incpcp", nargs="+")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.merge:
        videos = [v for v in cdnet.list_videos(args.dataset, ["intermittentObjectMotion"]) if v.name in VIDEOS]
        res = {}
        for name, cfg, extra in (("V0", "paper.toml", []),
                                 ("V2", "paper_verifier.toml", [f"ai.model.params.path={json.dumps(args.model)}",
                                                                "background.protect_requires_motion=false"])):
            ms = np.concatenate([run(v, cfg, extra) for v in videos])
            res[name] = {"mean": float(ms.mean()), "median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)),
                         "frames": int(ms.size)}
            print(name, res[name], flush=True)
        res["environment"] = {"platform": platform.platform(), "processor": platform.processor(),
                              "python": platform.python_version(), "numpy": np.__version__, "threads": 1}
        (OUT / "python.json").write_text(json.dumps(res, indent=1))
        return
    py = json.loads((OUT / "python.json").read_text())
    g = np.concatenate([np.loadtxt(f) for f in args.grasta]) * 1e3
    n = np.concatenate([np.loadtxt(f) for f in args.norst]) * 1e3
    summary = {"TimeVzeroMean": f"{py['V0']['mean']:.1f}", "TimeVzeroPninetyfive": f"{py['V0']['p95']:.1f}",
               "TimeVtwoMean": f"{py['V2']['mean']:.1f}", "TimeVtwoPninetyfive": f"{py['V2']['p95']:.1f}",
               "TimeGrastaMean": f"{g.mean():.1f}", "TimeNorstMean": f"{n.mean():.0f}"}
    for name, files in (("Orpca", args.orpca), ("Incpcp", args.incpcp)):
        if files:
            summary[f"Time{name}Mean"] = f"{(np.concatenate([np.loadtxt(f) for f in files]) * 1e3).mean():.1f}"
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
