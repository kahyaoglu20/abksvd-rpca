# Deployment on edge boards

## Install

```bash
python3 -m venv ~/abksvd && . ~/abksvd/bin/activate
pip install -e ".[fast,video]"          # NumPy + SciPy + OpenCV
pip install onnxruntime                  # CPU; or the vendor build (see below)
abksvd device                            # board, profile, limits, telemetry, providers
abksvd bench --scenarios crossing,clutter --frames 300
```

ONNX Runtime builds per platform:

| Board | Package | Provider order in the profile |
|---|---|---|
| Jetson Orin (JetPack 6) | NVIDIA's `onnxruntime-gpu` wheel for JetPack | TensorRT → CUDA → CPU |
| Intel CPU / iGPU / NPU | `onnxruntime-openvino` | OpenVINO → CPU |
| Raspberry Pi 5 | `onnxruntime` (aarch64 wheel) | CPU |
| RK3588 | `onnxruntime` for the CPU; the NPU needs an RKNN-based model plugin | CPU |
| Apple silicon | `onnxruntime` | CoreML → CPU |

## Threads

BLAS thread pools must be sized before NumPy loads; the CLI does it from
`--threads` or the profile's `threads`. On a 4-core board, leave room for
the camera driver and the model runtime — oversubscription costs more than
it gains. Programmatic users set `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS`
before importing NumPy.

## Choosing the work grid

`max_pixels` (profile, or `background.max_pixels`) bounds the work-grid
size; frames are box-filtered down to fit. Per-frame cost is roughly linear
in it. Smaller targets need a finer grid: a target should cover at least
2×2 grid cells. Start from the profile, measure with `abksvd bench`, and let
the governor coarsen further under load.

## Models

* Export once: `yolo export model=yolo11n.pt format=onnx` (add `half=True`
  or INT8 calibration for TensorRT/OpenVINO where supported).
* Prefer `ai.mode = "async"` on boards where a model call exceeds a frame
  period: the sensor loop never waits; results verify and label tracks a few
  frames later.
* Give models a budget, not a frame rate: `ai_budget_frac` per service level.
  The scheduler spends it where it is worth most.
* Do not ship `.pt` files to devices: they are Python pickles and execute
  code on load. ONNX is a data format.

## Running as a service

```ini
# /etc/systemd/system/abksvd.service
[Unit]
Description=ABKSVD perception
After=network-online.target

[Service]
User=abksvd
WorkingDirectory=/opt/abksvd
ExecStart=/opt/abksvd/venv/bin/abksvd run --config /etc/abksvd/site.toml --gui --host 0.0.0.0
Restart=on-failure
RestartSec=2
Nice=-5

[Install]
WantedBy=multi-user.target
```

## Console security

The console binds to `127.0.0.1` by default. Binding to any other address
requires a token; if none is configured, one is generated and printed with
the URL. Every API request must carry it (`?token=` or `X-Abksvd-Token`).
The console can pause processing and change parameters, so treat the token
as a credential, and put the device behind your usual network controls (a
VPN or an SSH tunnel: `ssh -L 8765:127.0.0.1:8765 board`).

## Telemetry

Temperatures come from `thermal_zones` (millidegrees), power from
`power_rails` (scaled by `power_scale` to watts). Paths differ between
kernel and JetPack versions: if `abksvd device` reports `n/a`, find the right
files under `/sys/class/thermal` and `/sys/bus/i2c/drivers/*/` and put them
in a profile. Without telemetry the governor still controls on frame time.

## Verified vs. unverified profiles

Built-in board profiles are marked `verified = false`: they are derived from
vendor documentation, not measured. Calibrate on the device — thread count,
`max_pixels`, thermal limits — and record the `abksvd bench` output with the
profile when you mark it verified.
