"""The operator console server: standard library only, nothing to build.

The device stays headless; the console is a static single page served from
here and rendered by whatever browser the operator has (laptop, tablet).
That division matters on a 5-watt board: the device never runs a UI
toolkit, never composes overlays, and encodes an image only when a browser
asks for one.

Endpoints::

    GET  /                       the console
    GET  /static/<file>          its script and stylesheet
    GET  /api/info               static facts: source, model card, device, levels, live controls
    GET  /api/state              latest result, run statistics, telemetry, recent events
    GET  /api/stream             the same as Server-Sent Events, pushed as results appear (≤ 20 Hz)
    GET  /api/frame/<layer>.png  scene | background | evidence | foreground
    POST /api/control            {"op": ...}: pause, resume, step, reset_background, set, pin_level, ai, source

Binding to anything but loopback requires a token; one is generated if
none is configured, and every API call must present it (``?token=`` or the
``X-Abksvd-Token`` header).
"""
from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .. import __version__
from ..config import GuiConfig
from ..pipeline.runner import Runner, result_to_json
from ..sensors.synthetic import SyntheticCamera
from .png import encode_png

_STATIC = {"app.js": "text/javascript; charset=utf-8", "app.css": "text/css; charset=utf-8",
           "index.html": "text/html; charset=utf-8", "favicon.svg": "image/svg+xml"}
_LAYERS = ("scene", "background", "evidence", "foreground")


class ConsoleServer:
    def __init__(self, runner: Runner, config: GuiConfig | None = None) -> None:
        self.runner = runner
        self.config = config or GuiConfig()
        loopback = self.config.host in ("127.0.0.1", "localhost", "::1")
        self.token = self.config.token or (None if loopback else secrets.token_urlsafe(12))
        self._png: dict[tuple[int, str], bytes] = {}
        self._png_lock = threading.Lock()
        handler = type("Handler", (_Handler,), {"console": self})
        self.httpd = ThreadingHTTPServer((self.config.host, self.config.port), handler)
        self.httpd.daemon_threads = True

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        return f"http://{shown}:{port}/" + (f"?token={self.token}" if self.token else "")

    def serve_forever(self) -> None:
        self.httpd.serve_forever(poll_interval=0.25)

    def start(self) -> ConsoleServer:
        threading.Thread(target=self.serve_forever, name="abksvd-console", daemon=True).start()
        return self

    def shutdown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    # ----------------------------------------------------------------- views

    def info(self) -> dict[str, Any]:
        pipe, src = self.runner.pipeline, self.runner.source
        model = pipe.model.card if pipe.model is not None else None
        prof = pipe.profile
        return {
            "version": __version__,
            "source": {"name": src.info.name, "modality": pipe.modality.name, "fps": src.info.fps,
                       "live": src.info.live, "synthetic": isinstance(src, SyntheticCamera)},
            "scenarios": list(SyntheticCamera.SCENARIOS),
            "model": None if model is None else {
                "name": model.name, "backend": model.backend, "input": model.input_size,
                "labels": len(model.labels) if model.labels else None, "notes": model.notes,
                "mode": pipe.executor.mode if pipe.executor else None},
            "device": {"name": prof.name, "description": prof.description, "verified": prof.verified,
                       "throttle_c": pipe.governor.config.throttle_c,
                       "thermal": "simulated" if pipe.thermal is not None else "sysfs"},
            "levels": [{"name": lv.name, "grid_scale": lv.grid_scale, "learn_every": lv.learn_every,
                        "ai_roi": lv.ai_roi, "ai_keyframe_scale": lv.ai_keyframe_scale,
                        "frame_stride": lv.frame_stride} for lv in pipe.governor.levels],
            "controls": pipe.controls(),
            "layers": list(_LAYERS),
        }

    def state(self) -> dict[str, Any]:
        version, res = self.runner.latest()
        pipe, st = self.runner.pipeline, self.runner.stats
        gov = pipe.governor
        out: dict[str, Any] = {
            "version": version,
            "result": None if res is None else result_to_json(res),
            "stats": {"frames_in": st.frames_in, "processed": st.processed, "dropped": st.dropped,
                      "skipped": st.skipped, "fps": round(st.fps, 2), "paused": st.paused, "running": st.running,
                      "finished": st.finished, "error": st.error},
            "telemetry": {k: (None if v is None else round(float(v), 3)) for k, v in pipe.telemetry.items()},
            "governor": {"level": gov.level, "name": gov.spec.name, "pinned": gov.pinned,
                         "period_ms": None if gov.period is None else round(gov.period * 1e3, 2)},
            "ai_enabled": pipe.ai_enabled,
            "tokens_ms": None if pipe.scheduler is None else round(pipe.scheduler.tokens_ms, 1),
            "events": [{"frame": e.frame, "kind": e.kind, "message": e.message, "severity": e.severity}
                       for e in list(self.runner.events)[-40:]],
        }
        if res is not None and res.display is not None:
            out["frame_size"] = [int(res.display.shape[1]), int(res.display.shape[0])]
        return out

    def frame_png(self, layer: str) -> bytes | None:
        version, res = self.runner.latest()
        if res is None or layer not in _LAYERS:
            return None
        key = (version, layer)
        with self._png_lock:
            if key in self._png:
                return self._png[key]
        img = res.display if layer == "scene" else res.layers.get(layer)
        if img is None:
            return None
        if layer == "scene" and img.shape[1] > self.config.max_width:
            step = int(np.ceil(img.shape[1] / self.config.max_width))
            img = img[::step, ::step]
        data = encode_png(np.ascontiguousarray(img))
        with self._png_lock:
            self._png = {k: v for k, v in self._png.items() if k[0] == version}
            self._png[key] = data
        return data

    def authorised(self, token: str | None) -> bool:
        return self.token is None or (token is not None and hmac.compare_digest(token, self.token))


class _Handler(BaseHTTPRequestHandler):
    console: ConsoleServer
    server_version = "abksvd-console"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet: the console is not a web server log
        pass

    # ------------------------------------------------------------- routing

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        path = url.path
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if not path.startswith("/api/"):
            return self._send(404, b"not found", "text/plain")
        if not self.console.authorised(self._token(url.query)):
            return self._json(401, {"error": "token required"})
        if path == "/api/info":
            return self._json(200, self.console.info())
        if path == "/api/state":
            return self._json(200, self.console.state())
        if path == "/api/stream":
            return self._stream()
        if path.startswith("/api/frame/") and path.endswith(".png"):
            data = self.console.frame_png(path[len("/api/frame/"):-4])
            if data is None:
                return self._send(404, b"no frame yet", "text/plain")
            return self._send(200, data, "image/png", cache=False)
        return self._json(404, {"error": "unknown endpoint"})

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        if url.path != "/api/control":
            return self._json(404, {"error": "unknown endpoint"})
        if not self.console.authorised(self._token(url.query)):
            return self._json(401, {"error": "token required"})
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 65536:
            return self._json(400, {"error": "expected a JSON body up to 64 KiB"})
        try:
            cmd = json.loads(self.rfile.read(length))
            if not isinstance(cmd, dict) or "op" not in cmd:
                raise ValueError("command must be an object with an 'op' field")
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        done = threading.Event()
        reply: dict[str, Any] = {}

        def on_reply(message: str, ok: bool) -> None:
            reply.update(message=message, ok=ok)
            done.set()

        self.console.runner.command(cmd, on_reply)
        if not done.wait(3.0):
            return self._json(202, {"ok": True, "message": "queued"})
        return self._json(200 if reply["ok"] else 400, reply)

    # ------------------------------------------------------------- helpers

    def _token(self, query: str) -> str | None:
        return self.headers.get("X-Abksvd-Token") or (parse_qs(query).get("token") or [None])[0]

    def _static(self, name: str) -> None:
        if name not in _STATIC:                       # whitelist: no path traversal possible
            return self._send(404, b"not found", "text/plain")
        data = (resources.files(__package__) / "static" / name).read_bytes()
        self._send(200, data, _STATIC[name], cache=False)

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload, allow_nan=False, default=_jsonable).encode(), "application/json")

    def _send(self, status: int, body: bytes, ctype: str, cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if not cache else "max-age=3600")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        runner, version, last_sent = self.console.runner, -1, 0.0
        try:
            while True:
                new = runner.wait(version, timeout=10.0)
                if new == version:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    continue
                version = new
                wait = 0.05 - (time.monotonic() - last_sent)   # at most 20 updates per second
                if wait > 0:
                    time.sleep(wait)
                payload = json.dumps(self.console.state(), allow_nan=False, default=_jsonable)
                self.wfile.write(f"data: {payload}\n\n".encode())
                self.wfile.flush()
                last_sent = time.monotonic()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and obj != obj:
        return None
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")
