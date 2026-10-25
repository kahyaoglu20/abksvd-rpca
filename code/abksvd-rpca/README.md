# ABKSVD-RPCA

**Edge-grade hybrid perception.** A robust low-rank model of the background
finds what changed in the scene; statistics decide what is significant; a
tracker decides what persists; a vision model is consulted only where and
when a look is worth its cost. Everything adapts to the board it runs on —
its cores, its temperature, its power — and to the sensor in front of it:
cameras, thermal cores, radar, lidar.

```
abksvd demo            # live console: synthetic street, simulated model, thermal model
abksvd bench           # speed and quality on six scenarios, with ground truth
abksvd run --source video --uri 0 --model yolo11n.onnx --gui
```

![The operator console: live view with tracks and model verdicts, pipeline timing, service-level ladder](docs/console.jpg)

---

## What it does

| Capability | How |
|---|---|
| **Background separation** at a fixed per-frame cost | Online robust subspace tracking (incremental SVD with forgetting, robust projection, protected pixels), bootstrapped and periodically re-anchored by Principal Component Pursuit (IALM with shape-aware Gram / adaptive block-Krylov SVD) |
| **Self-repair** | Scene-change re-learning; ghost detection (edges in the model but not the frame); illumination detection (structure-preserving or boundary-free changes); release of stale outliers; per-pixel noise map that learns flicker (foliage, water) |
| **Statistically calibrated detection** | z-scores against a robust, per-pixel noise scale; thresholds from the requested false-alarm rate; CA-CFAR for clutter-limited sensors; scores are Bonferroni significance, comparable across sensors |
| **Tracking** | Constant-velocity Kalman, two-stage (ByteTrack-style) association with a negative-log-likelihood cost and physical gating, explicit lifecycle, clutter rejection from model verdicts |
| **Budgeted vision models** | Attention scheduler (verify new tracks, refresh stale identities, periodic sweeps for stationary objects) under a token-bucket time budget; sync or async execution; late fusion; any ONNX detector (YOLO / YOLOE / RF-DETR / RT-DETR layouts) on CPU, CUDA, TensorRT, OpenVINO or CoreML |
| **Power- and heat-aware** | A governor moves along a ladder of service levels (grid resolution, update cadence, model use, frame stride) with Schmitt-trigger hysteresis on frame time and temperature; device profiles carry board knowledge as data |
| **Stabilisation** | Phase correlation + Lucas–Kanade refinement, corrected at full resolution; no OpenCV needed |
| **Sensor-agnostic** | Sources and modalities are plugins; camera, thermal, radar range–Doppler and lidar bird's-eye view are built in; new hardware registers through entry points |
| **Operator console** | Standard-library HTTP server + a static, build-free web page: layered live view, overlays, pipeline timing, service level, scene health, model activity, tracks, events, live parameters |

The core needs **only NumPy**. SciPy, ONNX Runtime, OpenCV and Pillow are
optional accelerators and adapters; without them everything still runs.

---

## Measured

Synthetic 320×240 street scenes with exact ground truth, 600 frames each,
first 90 frames (bootstrap) excluded. Desktop x86-64, **one BLAS thread**,
NumPy 2.2, no vision model. Reproduce with `abksvd bench --threads 1`.

| scenario | what it stresses | ms / frame | MOTA | IDF1 | pixel F |
|---|---|---:|---:|---:|---:|
| crossing | steady traffic, pedestrians, a small fast drone | 3.9 | 0.94 | 0.97 | 0.86 |
| stop-and-go | queued cars standing still at a light | 3.6 | 0.77 | 0.82 | 0.82 |
| clutter | wind-blown trees, shimmering water | 3.4 | 0.91 | 0.89 | 0.86 |
| low-light | 3× sensor noise, lower contrast | 3.6 | 0.68 | 0.79 | 0.73 |
| jitter | ±2 px camera vibration (stabilised) | 7.3 | 0.63 | 0.72 | 0.68 |
| lights | gain drift, then a floodlight switches on | 3.4 | 0.89 | 0.82 | 0.82 |

With the simulated vision model in the loop (`abksvd bench --ai`), stop-and-go
rises to MOTA 0.89 (model boxes split cars that touch in the queue), clutter
to IDF1 0.96, low-light to MOTA 0.73, and 95–100 % of matched tracks carry
the correct class. The simulated model reads synthetic ground truth through
an error model; it measures the scheduling and fusion machinery, not a
network. Radar range–Doppler (CA-CFAR path): MOTA 0.81, IDF1 0.89 at
~6 ms. Lidar bird's-eye view (200×200 cells): MOTA 0.76 at ~5 ms.

For comparison, measured on the same machine: the previous "stable" release
returns an empty background (pixel F 0.02); the earlier release reaches
F 0.71 on its own easier scene at ~91 ms per 80×60 frame.

> These are synthetic results. They prove the mechanisms and guard against
> regressions; the evaluation on real footage (CDnet 2014) is in the
> manuscripts at the root of this repository.

---

## Quick start

```bash
pip install -e .            # NumPy only
pip install -e .[all]       # + SciPy, ONNX Runtime, OpenCV, Pillow, pytest
abksvd demo                 # opens the console at http://127.0.0.1:8765
```

Real sources:

```bash
abksvd run --source video --uri 0 --gui                         # USB / V4L2 camera
abksvd run --source video --uri rtsp://cam/stream --gui         # IP camera
abksvd run --source video --uri "nvarguscamerasrc ! … ! appsink" --gui   # Jetson CSI
abksvd run --source images --uri ./frames --fast --record out.jsonl
abksvd run --config configs/radar.toml --gui
```

With a real detector (export once, run anywhere ONNX Runtime runs):

```bash
yolo export model=yolo11n.pt format=onnx
abksvd run --source video --uri 0 --model yolo11n.onnx --set ai.mode=\"async\" --gui
```

From Python:

```python
from abksvd.config import Config
from abksvd.pipeline.engine import Pipeline

pipeline, source = Pipeline.from_config(Config.load("configs/default.toml"))
for frame in source:
    result = pipeline.process(frame)          # FrameResult: tracks, detections, scene, timings
    for track in result.tracks:
        print(track.id, track.state.value, track.label, track.bbox)
```

Inspect the machine and the plugins:

```bash
abksvd device       # board, profile, thermal limits, live telemetry, ONNX providers
abksvd plugins      # sources, modalities, models — and what is missing for each
```

---

## Architecture

```
            ┌────────────┐   ┌────────────┐   ┌──────────────────────────────┐
 sensor ───▶│  Source    │──▶│  Modality  │──▶│  BackgroundModel (work grid) │
            │ (plugin)   │   │ (physics)  │   │  stabilise → project → learn │
            └────────────┘   └────────────┘   │  PCP bootstrap / re-anchor   │
                                              └──────────────┬───────────────┘
                                                   residual, per-pixel σ
                                                             ▼
   ┌──────────────┐   ROI jobs    ┌──────────────┐    ┌─────────────┐
   │  Attention   │◀──── tracks ──│   Tracker    │◀───│  Detector   │◀── screen: ghosts,
   │  scheduler   │               │ (Kalman, NLL │    │  z-map/CFAR │    light, scene change
   │ token bucket │──▶ executor ─▶│  association)│    └─────────────┘
   └──────────────┘   (model)  fuse└──────┬───────┘
          ▲                               │ protect confirmed tracks (no ghosting)
          │                               ▼
   ┌──────┴──────┐  frame time, temperature        ┌──────────────────┐
   │  Governor   │◀────────────────────────────────│ FrameResult  ────┼──▶ console, JSONL
   │ level ladder│──▶ grid scale, cadence, budget  └──────────────────┘
   └─────────────┘
```

| Package | Responsibility |
|---|---|
| `abksvd.core` | Pure math: proximal maps, partial SVD backends, PCP, online robust subspace, robust statistics |
| `abksvd.sensors` | Source and Modality contracts; synthetic camera/radar/lidar; video, image, NumPy sources |
| `abksvd.pipeline` | Background stage, per-frame engine, real-time runner |
| `abksvd.detect` | z-score / CFAR detection, labelling, blob statistics |
| `abksvd.track` | Kalman filter, assignment, tracker lifecycle |
| `abksvd.perception` | Model contract, ONNX and simulated backends, scheduler, executors, fusion |
| `abksvd.platform` | Device profiles (TOML), telemetry, governor |
| `abksvd.gui` | Console server and static page |
| `abksvd.eval` | Metrics from their definitions (SSIM, CLEAR-MOT, IDF1) and the benchmark |

Further reading: [docs/architecture.md](docs/architecture.md) ·
[docs/algorithms.md](docs/algorithms.md) · [docs/extending.md](docs/extending.md) ·
[docs/deployment.md](docs/deployment.md)

---

## Tests

```bash
pip install -e .[dev]
pytest                       # 65 tests, ~3 minutes
```

The suite checks properties the theory guarantees (proximal optimality,
exact PCP recovery, scale equivariance, false-alarm rates), behaviours the
system promises (no ghosting under protection, ghost healing, identity
through crossings, clutter rejection, graceful thermal degradation), quality
floors on every sensor family, a real ONNX Runtime session built from a
hand-encoded model, and the console's HTTP API including token enforcement.

## Licence

Apache-2.0.
