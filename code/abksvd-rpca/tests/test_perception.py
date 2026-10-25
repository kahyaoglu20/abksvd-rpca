"""Vision-model layer: scheduling under a budget, fusion, and the ONNX backend."""

import numpy as np
import pytest

from abksvd.perception import AttentionScheduler, ModelCard, SchedulerConfig, fuse, nms
from abksvd.perception.backends.onnx import OnnxDetector
from abksvd.types import Detection, DetectionSource, TrackState, TrackView


def view(tid, box, state=TrackState.CONFIRMED, verified=None, hits=5, label_score=0.0):
    return TrackView(tid, state, box, (0.0, 0.0), 0.9, None, label_score, 1.0, hits, 0, verified)


# --------------------------------------------------------------- scheduling

def test_token_bucket_lets_a_slow_model_run_at_the_granted_average():
    sched = AttentionScheduler(SchedulerConfig(keyframe_s=0.0), ModelCard("m", nominal_ms=40.0))
    tracks = [view(1, (10, 10, 30, 30))]
    ran = 0
    for k in range(100):
        plan = sched.plan(k / 30, (240, 320), tracks, lambda _: -1e9, budget_ms=10.0,
                          allow_roi=True, keyframe_scale=1.0)
        ran += len(plan.jobs)
    # 10 ms per frame buys a 40 ms look every 4 frames.
    assert 23 <= ran <= 26


def test_verification_first_then_refresh_and_sweeps():
    sched = AttentionScheduler(SchedulerConfig(keyframe_s=1.0, reverify_s=2.0), ModelCard("m", nominal_ms=5.0))
    fresh = view(1, (10, 10, 30, 30), verified=None)
    stale = view(2, (100, 100, 120, 120), verified=True, label_score=0.4)
    plan = sched.plan(10.0, (240, 320), [fresh, stale], lambda tid: 0.0 if tid == 2 else -1e9, None, True, 1.0)
    kinds = [(j.kind, j.reason) for j in plan.jobs]
    assert ("roi", "verify") in kinds and ("roi", "refresh") in kinds and ("keyframe", "sweep") in kinds
    assert plan.jobs[0].reason == "verify" or plan.jobs[0].kind == "keyframe"


def test_level_without_models_schedules_nothing():
    sched = AttentionScheduler(SchedulerConfig(), ModelCard("m"))
    plan = sched.plan(0.0, (240, 320), [view(1, (0, 0, 10, 10))], lambda _: -1e9, 10.0, False, 0.0)
    assert not plan.jobs and plan.skipped == "disabled at this level"


def test_neighbouring_rois_share_one_crop():
    sched = AttentionScheduler(SchedulerConfig(keyframe_s=0.0, roi_min=64), ModelCard("m", nominal_ms=1.0))
    plan = sched.plan(0.0, (240, 320), [view(1, (100, 100, 110, 110)), view(2, (112, 100, 122, 110))],
                      lambda _: -1e9, None, True, 0.0)
    assert len(plan.jobs) == 1 and sorted(plan.jobs[0].track_ids) == [1, 2]


# ------------------------------------------------------------------ fusion

def test_fusion_combines_evidence_and_keeps_stationary_model_finds():
    motion = [Detection((10, 10, 20, 20), 0.6, DetectionSource.MOTION, snr=7.0)]
    ai = [Detection((8, 8, 22, 22), 0.8, DetectionSource.AI, label="person", label_score=0.8),
          Detection((100, 100, 140, 120), 0.7, DetectionSource.AI, label="vehicle"),
          Detection((200, 200, 210, 210), 0.2, DetectionSource.AI, label="vehicle")]
    out = fuse(motion, ai, min_ai_score=0.35)
    fused = [d for d in out if d.source is DetectionSource.FUSED]
    assert len(fused) == 1 and fused[0].label == "person" and fused[0].bbox == (8, 8, 22, 22)
    assert abs(fused[0].score - (1 - 0.4 * 0.2)) < 1e-9
    assert any(d.label == "vehicle" and d.source is DetectionSource.AI for d in out)
    assert len(out) == 2                                  # the weak unmatched model box is dropped


def test_nms_suppresses_overlaps_only():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert list(keep) == [0, 2]


# -------------------------------------------------------------- ONNX backend

def test_yolo_decoder_handles_both_layouts_and_class_aware_nms():
    det = OnnxDetector("unused.onnx", decoder="yolo", input_size=64, labels=["a", "b"], score_threshold=0.3)
    raw = np.array([
        [32, 32, 10, 10, 0.9, 0.1],     # class a
        [33, 32, 10, 10, 0.8, 0.1],     # overlaps the first, same class → suppressed
        [33, 32, 10, 10, 0.1, 0.7],     # same place, other class → kept
        [10, 10, 4, 4, 0.1, 0.2],       # below threshold
    ], np.float32)
    for layout in (raw.T[None], raw[None]):
        boxes, scores, classes = det.decode([layout])
        assert sorted(classes.tolist()) == [0, 1]
        np.testing.assert_allclose(boxes[np.argmax(scores)], [27, 27, 37, 37])


def test_detr_decoder_scales_normalised_boxes():
    det = OnnxDetector("unused.onnx", decoder="detr", input_size=100, score_threshold=0.5)
    boxes = np.array([[[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.1, 0.1]]], np.float32)
    logits = np.array([[[4.0, -4.0], [-4.0, -4.0]]], np.float32)
    b, s, c = det.decode([boxes, logits])
    np.testing.assert_allclose(b, [[40, 30, 60, 70]], atol=1e-4)
    assert c.tolist() == [0] and s[0] > 0.98


# A tiny hand-encoded ONNX graph: one Constant node producing a YOLO-layout tensor.
# Encoding protobuf by hand keeps the test free of the `onnx` package while still
# exercising a real ONNX Runtime session, provider selection and metadata parsing.

def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _field(num: int, wire: int, payload) -> bytes:
    key = _varint((num << 3) | wire)
    if wire == 0:
        return key + _varint(payload)
    data = payload.encode() if isinstance(payload, str) else payload
    return key + _varint(len(data)) + data


def _tensor_type(dims) -> bytes:
    shape = b"".join(_field(1, 2, _field(1, 0, d)) for d in dims)
    return _field(1, 2, _field(1, 0, 1) + _field(2, 2, shape))   # TypeProto.tensor_type


def _onnx_model(output: np.ndarray, names: str) -> bytes:
    tensor = b"".join(_field(1, 0, d) for d in output.shape) + _field(2, 0, 1) + \
        _field(9, 2, output.astype("<f4").tobytes())
    attr = _field(1, 2, "value") + _field(5, 2, tensor) + _field(20, 0, 4)
    node = _field(2, 2, "output0") + _field(4, 2, "Constant") + _field(5, 2, attr)
    graph = (_field(1, 2, node) + _field(2, 2, "g")
             + _field(11, 2, _field(1, 2, "images") + _field(2, 2, _tensor_type((1, 3, 64, 64))))
             + _field(12, 2, _field(1, 2, "output0") + _field(2, 2, _tensor_type(output.shape))))
    return (_field(1, 0, 8) + _field(7, 2, graph) + _field(8, 2, _field(1, 2, "") + _field(2, 0, 13))
            + _field(14, 2, _field(1, 2, "names") + _field(2, 2, names)))


def test_onnx_runtime_session_end_to_end(tmp_path):
    pytest.importorskip("onnxruntime")
    out = np.zeros((1, 6, 3), np.float32)
    out[0, :, 0] = [32, 40, 16, 8, 0.05, 0.9]          # a "car": centre (32, 40), 16×8, in input pixels
    path = tmp_path / "tiny.onnx"
    path.write_bytes(_onnx_model(out, "{0: 'person', 1: 'car'}"))
    model = OnnxDetector(str(path), decoder="yolo", input_size=64, score_threshold=0.5)
    model.load()
    assert model.card.labels == ("person", "car")
    # A 128×256 crop letterboxes to 32×64 inside 64×64, 16 rows of padding on top:
    # input (24..40, 36..44) → crop ((24−0)/0.25 .. 40/0.25, (36−16)/0.25 .. (44−16)/0.25).
    from abksvd.perception import Crop
    dets = model.infer([Crop(np.zeros((128, 256, 3), np.uint8), (0, 0, 256, 128), 0)])[0]
    assert len(dets) == 1 and dets[0].label == "car"
    np.testing.assert_allclose(dets[0].bbox, [96, 80, 160, 112], atol=1e-3)


def test_nominal_costs_make_the_schedule_independent_of_measured_latency():
    from abksvd.perception.model import ModelCard
    from abksvd.perception.scheduler import AttentionScheduler, SchedulerConfig
    card = ModelCard(name="m", nominal_ms=50.0)
    fixed = AttentionScheduler(SchedulerConfig(learn_costs=False), card)
    assert fixed.config.learn_costs is False
    learned = AttentionScheduler(SchedulerConfig(), card)
    learned.costs.observe("roi", 500.0)
    assert learned.costs.estimate("roi") > 50.0          # learning moves the estimate …
    assert fixed.costs.estimate("roi") == 50.0           # … the fixed schedule keeps the card's cost


def test_a_model_slower_than_the_burst_capacity_still_runs_at_the_granted_rate():
    from abksvd.perception.model import ModelCard
    from abksvd.perception.scheduler import AttentionScheduler, SchedulerConfig
    sched = AttentionScheduler(SchedulerConfig(learn_costs=False, keyframe_s=0.0001, burst_frames=4.0),
                               ModelCard(name="slow", nominal_ms=150.0))
    looks = 0
    for k in range(900):                                  # 30 s at 30 fps, 16.7 ms granted per frame
        plan = sched.plan(k / 30.0, (240, 320), [], lambda tid: float("-inf"), 1000.0 / 30.0 * 0.5,
                          allow_roi=True, keyframe_scale=1.0)
        looks += len(plan.jobs)
    assert 95 <= looks <= 101                             # 900 × 16.7 ms / 150 ms = 100 looks
