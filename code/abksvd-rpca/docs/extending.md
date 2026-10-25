# Extending: new sensors, modalities, models and boards

Every extension point is a small contract plus a name in a registry. None
requires editing this package. A complete, runnable example of a new sensor
is [`examples/custom_sensor.py`](../examples/custom_sensor.py).

## Decide what you are adding

| You have… | Add a… | Reuse… |
|---|---|---|
| a new camera, thermal core, radar or lidar *device* | **Source** | the existing modality for its physics |
| a new *kind of data* (sonar waterfall, event camera, RF spectrogram, occupancy grid) | **Modality** (and usually a Source) | the whole pipeline |
| a new neural network | **VisionModel**, or just an ONNX export | the scheduler, executors, fusion |
| a new board | **device profile** (TOML) | everything |

## Sources

```python
from abksvd.registry import SOURCES
from abksvd.sensors import Source, SourceInfo

@SOURCES.register("acme.radar")
class AcmeRadar(Source):
    def __init__(self, host: str, port: int = 5000):
        super().__init__()
        self.link = connect(host, port)                       # your driver
        self.info = SourceInfo("acme.radar", modality="radar", fps=20.0, live=True)

    def _read(self):
        packet = self.link.receive()                          # blocking read
        if packet is None:
            return None                                       # end of stream
        return packet.range_doppler, packet.timestamp_s, {"heading": packet.heading}

    def close(self):
        super().close()
        self.link.close()

    @classmethod
    def available(cls):
        try:
            import acme_driver  # noqa: F401
        except ImportError:
            return False, "pip install acme-driver"
        return True, ""
```

* Return `(data, timestamp, meta)`. Give the device's timestamp when it has
  one; the tracker uses real time steps, so jitter and drops are handled.
* `live=True` tells the runner not to pace the source (the device does).
* Anything in `meta` reaches the model crops (`Crop.meta`) and the recorder.

## Modalities

A modality makes the pipeline's assumption true for your physics: *signal =
low-rank background + sparse targets + roughly additive noise.*

```python
from abksvd.registry import MODALITIES
from abksvd.sensors import Modality

@MODALITIES.register("sonar")
class SonarModality(Modality):
    name = "sonar"
    detect_defaults = {"method": "cfar", "polarity": "positive"}   # clutter varies with range
    noise_floor = 0.25                                              # dB: below this, nothing is real

    def signal(self, frame):
        power = np.abs(frame.data) ** 2
        return (10 * np.log10(power + 1e-12)).astype(np.float32)   # multiplicative → additive

    def ai_image(self, frame):
        return None                                                 # no vision model applies
```

Rules that matter:

* **Never normalise per frame.** Min–max stretching every frame destroys the
  temporal consistency the background model relies on. Put display stretching
  in `display()` only.
* Turn multiplicative noise into additive noise (log domain) and declare the
  smallest meaningful residual as `noise_floor` — sparse or quantised data
  (mostly exact zeros) otherwise yields a zero noise estimate.
* `detect_defaults` picks the detector for your statistics: global threshold
  for homogeneous noise, CA-CFAR for clutter that varies across the map.

## Vision models

The simplest path needs no code: export to ONNX and point the config at it.

```toml
[ai]
enabled = true
mode = "async"                  # never block the sensor loop on a slow model
[ai.model]
kind = "onnx"
[ai.model.params]
path = "models/yolo11n.onnx"
decoder = "yolo"                # yolo | yolo-nms | detr
input_size = 640
score_threshold = 0.35
```

Execution providers and threads come from the device profile. For anything
ONNX cannot express, implement the contract:

```python
from abksvd.perception import ModelCard, VisionModel
from abksvd.registry import MODELS
from abksvd.types import Detection, DetectionSource

@MODELS.register("acme.npu-detector")
class AcmeNpuDetector(VisionModel):
    def __init__(self, path: str):
        self.path = path
        self.card = ModelCard("acme-det", labels=("person", "vehicle"), input_size=320,
                              nominal_ms=12.0, backend="acme-npu")

    def load(self):
        self.engine = acme_npu.load(self.path)

    def infer(self, crops):
        out = []
        for crop in crops:                         # crop.image: RGB uint8 region of the frame
            boxes = self.engine.run(crop.image)    # → boxes in crop pixels
            out.append([Detection(b.xyxy, b.score, DetectionSource.AI, label=b.name,
                                  label_score=b.score, model=self.card.name) for b in boxes])
        return out
```

`nominal_ms` is only the starting estimate; the scheduler learns the real
latency from measurements and budgets accordingly.

## Device profiles

```toml
# my-board.toml — load with  --device my-board.toml
name = "my-board"
description = "Quad A55 @ 1.8 GHz, 2 GB, passive heatsink"
verified = false
match = ["My Board Rev"]                    # substring of /proc/device-tree/model, for auto-detection
threads = 4
max_pixels = 8000                           # work-grid budget
onnx_providers = ["CPUExecutionProvider"]
thermal_zones = ["/sys/class/thermal/thermal_zone0/temp"]
power_rails = []
throttle_c = 75.0
resume_c = 65.0

[[levels]]                                  # optional: your own service ladder
name = "full"
ai_budget_frac = 0.3
[[levels]]
name = "lean"
grid_scale = 2
learn_every = 2
ai_roi = false
ai_keyframe_scale = 0.0
```

Calibrate with `abksvd bench --device my-board.toml` on the board itself,
then set `verified = true`.

## Packaging a plugin

```toml
# your package's pyproject.toml
[project.entry-points."abksvd.sources"]
"acme.radar" = "acme_abksvd.radar:AcmeRadar"
[project.entry-points."abksvd.modalities"]
"sonar" = "acme_abksvd.sonar:SonarModality"
[project.entry-points."abksvd.models"]
"acme.npu-detector" = "acme_abksvd.npu:AcmeNpuDetector"
```

After `pip install`, `abksvd plugins` lists them with their availability, and
configurations can name them. A plugin that fails to import is listed with
the error instead of breaking the program.
