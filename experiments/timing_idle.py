"""Per-frame cost on one idle desktop core (J6, partial): frozen method with and without the verifier.

Runs V0 and V2 sequentially on three IOM videos at 320x240 (parking, sofa, streetLight), one BLAS
thread, one ONNX thread, nothing else running; times ``Pipeline.process`` only (no image decoding or
mask writing), excluding the first 100 frames of each video. MATLAB baselines are timed separately
on the same three videos (``baselines/timing_idle.m``; ``run_baseline`` writes per-frame compute times
for the temporal ROI, on its <= 20 000-cell grid) and merged by ``--merge``.

    python experiments/timing_idle.py --dataset <cdnet>/dataset --model <onnx>
    python experiments/timing_idle.py --merge --grasta <file>... --norst <file>... [--orpca <file>... --incpcp <file>...]

Added 2026-12-05 (registry E23): the detector-only variant (DONLY of J11/J12: full-frame detector sweeps every
ninth frame, no tracker), with V0 re-run as a check that the machine is in the state of the first measurement,
and the segmentation network of the semantic baseline (E19) on the same core, in float32, at the input size of E19.

    python experiments/timing_idle.py --donly --dataset <cdnet>/dataset --model <onnx> --semantic <models>/csail_ppm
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


def run(video, cfg_file, extra, donly_model=None):
    src = json.dumps(os.path.join(video.path, "input").replace("\\", "/"))
    cfg = Config.load(str(ROOT / "code" / "abksvd-rpca" / "configs" / cfg_file),
                      ['source.kind="images"', f'source.params={{path={src}, pattern="in*.jpg", fps=30.0}}', *extra])
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    if donly_model is not None:                      # as in j11_runs.work for DONLY
        sys.path.insert(0, str(ROOT / "experiments"))
        from j11_runs import DONLY_EVERY, DetectorOnly
        from abksvd.registry import MODELS
        m = MODELS.create("onnx", path=donly_model, decoder="yolo-nms", input_size=640, score_threshold=0.3,
                          threads=1, providers=["CPUExecutionProvider"], nominal_ms=150.0)
        m.load()
        pipe.protect_override = DetectorOnly(m, pipe.modality, DONLY_EVERY)
    ms = []
    for frame in source:
        t0 = time.perf_counter()
        pipe.process(frame)
        ms.append((time.perf_counter() - t0) * 1e3)
    pipe.close()
    return ms[100:]


def stats(ms):
    ms = np.asarray(ms)
    return {"mean": float(ms.mean()), "median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)),
            "frames": int(ms.size)}


def time_semantic(videos, weights, per_video=12, stride=50, warmup=2):
    """Forward pass of E19's network on one thread, float32 on the CPU, as in e19_semantic_bgs.Semantics."""
    import torch
    from PIL import Image
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "experiments"))
    from e19_semantic_bgs import RELEVANT, SHORT, build_network
    F = torch.nn.functional
    net = build_network(pathlib.Path(weights)).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    rel = torch.tensor([c - 1 for c in RELEVANT])
    ms, size = [], None
    for v in videos:
        files = sorted(pathlib.Path(v.path, "input").glob("in*.jpg"))[100::stride][:per_video + warmup]
        for i, f in enumerate(files):
            rgb = np.asarray(Image.open(f).convert("RGB"))[None]
            t0 = time.perf_counter()
            with torch.inference_mode():
                x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
                h, w = x.shape[-2:]
                scale = SHORT / min(h, w)
                th, tw = (max(8, int(round(q * scale / 8)) * 8) for q in (h, w))
                x = F.interpolate(x, (th, tw), mode="bilinear", align_corners=False)
                logit = net((x - mean) / std)
                up = F.interpolate(logit, (h, w), mode="bilinear", align_corners=False)
                p = up.softmax(1)[0, rel].sum(0)
            dt = (time.perf_counter() - t0) * 1e3
            size = (int(th), int(tw))
            if i >= warmup:
                ms.append(dt)
            assert p.shape == (h, w)
    out = stats(ms)
    out["input"] = list(size)
    out["dtype"] = "float32"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--model")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--grasta", nargs="+")
    ap.add_argument("--norst", nargs="+")
    ap.add_argument("--orpca", nargs="+")
    ap.add_argument("--incpcp", nargs="+")
    ap.add_argument("--donly", action="store_true")
    ap.add_argument("--semantic")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.donly:
        videos = [v for v in cdnet.list_videos(args.dataset, ["intermittentObjectMotion"]) if v.name in VIDEOS]
        res = {}
        for name, donly in (("V0_check", None), ("DONLY", args.model)):
            res[name] = stats(np.concatenate([run(v, "paper.toml", [], donly) for v in videos]))
            print(name, res[name], flush=True)
        if args.semantic:
            res["SEMNET"] = time_semantic(videos, args.semantic)
            print("SEMNET", res["SEMNET"], flush=True)
        import onnxruntime
        res["environment"] = {"platform": platform.platform(), "processor": platform.processor(),
                              "python": platform.python_version(), "numpy": np.__version__,
                              "onnxruntime": onnxruntime.__version__, "threads": 1}
        if args.semantic:
            import torch
            res["environment"]["torch"] = torch.__version__
        (OUT / "python_donly.json").write_text(json.dumps(res, indent=1))
        summary = json.loads((OUT / "summary.json").read_text())
        summary["TimeDonlyMean"] = f"{res['DONLY']['mean']:.1f}"
        summary["TimeDonlyPninetyfive"] = f"{res['DONLY']['p95']:.1f}"
        summary["TimeVzeroCheckMean"] = f"{res['V0_check']['mean']:.1f}"
        if "SEMNET" in res:
            summary["TimeSemNetMean"] = f"{res['SEMNET']['mean'] / 1e3:.1f}"     # seconds per frame
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
        print(summary)
        return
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
