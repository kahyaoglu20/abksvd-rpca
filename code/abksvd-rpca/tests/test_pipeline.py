"""End to end: every sensor family through the same pipeline, the runner, and the console server."""
import json
import struct
import time
import urllib.request
import zlib

import numpy as np
import pytest

from abksvd.config import Config
from abksvd.eval.metrics import MOTAccumulator, ssim
from abksvd.gui.png import encode_png
from abksvd.pipeline.engine import Pipeline
from abksvd.pipeline.runner import Runner
from abksvd.types import TrackState


def build(*sets):
    cfg = Config.load(None, ["realtime=false", 'device.profile="generic"', *sets])
    return Pipeline.from_config(cfg)


def track_quality(pipe, source, warmup=90, iou=0.2):
    mot = MOTAccumulator(iou_threshold=iou)
    for frame in source:
        res = pipe.process(frame)
        if res is None or frame.index < warmup:
            continue
        mot.update([(o["id"], o["bbox"]) for o in frame.meta["objects"]],
                   [(t.id, t.bbox) for t in res.tracks if t.state in (TrackState.CONFIRMED, TrackState.COASTING)])
    pipe.close()
    return mot


@pytest.mark.parametrize("scenario, floor", [("crossing", 0.85), ("clutter", 0.8), ("lights", 0.75)])
def test_camera_tracking_quality_floor(scenario, floor):
    pipe, src = build(f'source.params={{scenario="{scenario}", frames=420}}')
    mot = track_quality(pipe, src)
    assert mot.mota > floor and mot.idf1 > 0.7, mot.summary()


def test_radar_and_lidar_run_through_the_same_pipeline():
    for kind, floor in (("synthetic.radar", 0.6), ("synthetic.lidar", 0.5)):
        pipe, src = build(f'source.kind="{kind}"', "source.params={frames=240}")
        mot = track_quality(pipe, src, warmup=60, iou=0.05)
        assert mot.mota > floor, (kind, mot.summary())


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_vision_model_verifies_and_labels_tracks(mode):
    pipe, src = build('source.params={scenario="crossing", frames=240}', 'ai.model="simulated"',
                      "ai.enabled=true", f'ai.mode="{mode}"', "ai.model.params={latency_ms=5.0}")
    labelled = 0
    try:
        for frame in src:
            res = pipe.process(frame)
            labelled = max(labelled, sum(1 for t in res.tracks if t.label and t.verified))
            if mode == "async":
                time.sleep(0.002)               # give the worker thread a chance, as a real camera would
    finally:
        pipe.close()
    assert labelled >= 2


def test_governor_degrades_gracefully_when_the_board_heats_up():
    pipe, src = build('source.params={scenario="crossing", frames=300}', "device.simulate_thermal=true",
                      "governor.throttle_c=50", "governor.resume_c=45")
    pipe.thermal.temp = 60.0                      # already hot
    levels = []
    for f in src:
        pipe.process(f)                           # may return None: the deepest level skips frames
        levels.append(pipe.governor.level)
    assert max(levels) >= 1
    assert pipe.skipped == 0 or pipe.governor.spec.frame_stride > 1 or max(levels) == len(pipe.governor.levels) - 1


def test_runner_commands_and_recording(tmp_path):
    out = tmp_path / "run.jsonl"
    pipe, src = build('source.params={scenario="crossing", frames=80}')
    runner = Runner(pipe, src, realtime=False, record=str(out))
    replies = []
    runner.command({"op": "set", "key": "detect.pfa", "value": 1e-5}, lambda m, ok: replies.append((m, ok)))
    runner.command({"op": "pin_level", "level": 1}, lambda m, ok: replies.append((m, ok)))
    runner.command({"op": "set", "key": "detect.nope", "value": 1}, lambda m, ok: replies.append((m, ok)))
    stats = runner.run()
    assert stats.processed == 80 and stats.error is None
    assert [ok for _, ok in replies] == [True, True, False]
    assert pipe.detector.config.pfa == 1e-5 and pipe.governor.level == 1
    lines = out.read_text().splitlines()
    assert len(lines) == 80 and json.loads(lines[-1])["frame"] == 79


def test_console_server_serves_state_frames_and_controls():
    from abksvd.config import GuiConfig
    from abksvd.gui.server import ConsoleServer

    pipe, src = build('source.params={scenario="crossing", frames=100000}')
    pipe.capture_layers = True
    runner = Runner(pipe, src, realtime=True).start()
    server = ConsoleServer(runner, GuiConfig(port=0, token="secret")).start()
    base = f"http://127.0.0.1:{server.httpd.server_address[1]}"
    try:
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/api/info")                        # no token
        info = json.load(urllib.request.urlopen(f"{base}/api/info?token=secret"))
        assert info["source"]["synthetic"] and len(info["levels"]) == 5 and info["controls"]
        deadline = time.time() + 10
        while time.time() < deadline:
            state = json.load(urllib.request.urlopen(f"{base}/api/state?token=secret"))
            if state["result"] is not None:
                break
            time.sleep(0.1)
        assert state["result"]["scene"]["grid"] == [120, 160]
        png = urllib.request.urlopen(f"{base}/api/frame/evidence.png?token=secret").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (160, 120)
        req = urllib.request.Request(f"{base}/api/control?token=secret", data=json.dumps({"op": "pause"}).encode(),
                                     headers={"Content-Type": "application/json"})
        assert json.load(urllib.request.urlopen(req))["ok"] is True
        assert urllib.request.urlopen(f"{base}/").read().startswith(b"<!doctype html>")
    finally:
        server.shutdown()
        runner.stop()
        pipe.close()


# ------------------------------------------------------------------- metrics

def test_png_encoder_round_trips():
    img = (np.arange(12 * 7 * 3) % 251).astype(np.uint8).reshape(7, 12, 3)
    data = encode_png(img)
    idat = data[data.index(b"IDAT") + 4: data.index(b"IEND") - 8]
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(7, 1 + 36)
    np.testing.assert_array_equal(raw[:, 1:].reshape(7, 12, 3), img)


def test_ssim_properties():
    rng = np.random.default_rng(0)
    a = rng.random((64, 64))
    assert abs(ssim(a, a) - 1.0) < 1e-12
    assert ssim(a, a + 0.3 * rng.random((64, 64))) < 0.95
    assert ssim(a, 1.0 - a) < 0.0


def test_clear_mot_counts_switches_and_idf1():
    mot = MOTAccumulator()
    box = (0, 0, 10, 10)
    for k in range(10):
        mot.update([(1, box)], [(7 if k < 5 else 8, box)])     # identity changes halfway
    s = mot.summary()
    assert s["IDSW"] == 1 and s["FP"] == 0 and s["FN"] == 0
    assert abs(s["MOTA"] - 0.9) < 1e-9 and abs(s["IDF1"] - 0.5) < 1e-9
