"""Command line: ``abksvd run | demo | bench | plugins | device``.

Thread counts must be fixed before NumPy loads its BLAS, so this module
parses arguments first and imports the numerical stack afterwards.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="abksvd", description="Edge-grade hybrid perception: robust low-rank "
                                "separation, statistical detection, tracking and budgeted vision models.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--threads", type=int, default=None, help="BLAS / ONNX Runtime threads (default: device profile)")
        sp.add_argument("--device", default=None, help="device profile: auto, a built-in name, or a .toml path")

    run = sub.add_parser("run", help="process a source, optionally with the operator console")
    run.add_argument("--config", "-c", help="TOML or JSON configuration file")
    run.add_argument("--source", help="source plugin, e.g. synthetic.camera, video, images, npy")
    run.add_argument("--uri", help="shorthand for the source's path/uri parameter")
    run.add_argument("--scenario", help="synthetic scenario (crossing, stop-and-go, clutter, low-light, jitter, lights)")
    run.add_argument("--model", help="'simulated' or a path to an .onnx detector")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override any setting")
    run.add_argument("--gui", action="store_true", help="serve the operator console")
    run.add_argument("--host", help="console address (default 127.0.0.1)")
    run.add_argument("--port", type=int, help="console port (default 8765)")
    run.add_argument("--frames", type=int, help="stop after this many input frames")
    run.add_argument("--record", help="write per-frame results as JSON lines")
    run.add_argument("--fast", action="store_true", help="do not pace recorded sources at their native rate")
    common(run)

    demo = sub.add_parser("demo", help="console + synthetic street + simulated model + thermal model")
    demo.add_argument("--scenario", default="stop-and-go")
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=8765)
    demo.add_argument("--no-browser", action="store_true")
    common(demo)

    bench = sub.add_parser("bench", help="speed and quality on the synthetic scenarios")
    bench.add_argument("--scenarios", default="crossing,stop-and-go,clutter,low-light,jitter,lights")
    bench.add_argument("--frames", type=int, default=600)
    bench.add_argument("--size", default="320x240", help="WIDTHxHEIGHT")
    bench.add_argument("--ai", action="store_true", help="include the simulated vision model")
    bench.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    common(bench)

    sub.add_parser("plugins", help="list sources, modalities and models, with availability")
    dev = sub.add_parser("device", help="show the detected board, profile and live telemetry")
    dev.add_argument("--device", default="auto")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):      # legacy consoles: never die on a glyph
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = _parser().parse_args(argv)
    if args.cmd in ("run", "demo", "bench"):
        _pin_threads(args)
    handler = {"run": _cmd_run, "demo": _cmd_demo, "bench": _cmd_bench, "plugins": _cmd_plugins,
               "device": _cmd_device}[args.cmd]
    try:
        return handler(args) or 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
        print(f"abksvd: error: {exc}", file=sys.stderr)
        return 2


# ----------------------------------------------------------------- commands

def _run_overrides(args) -> list[str]:
    sets = []
    if args.source:
        sets.append(f'source.kind="{args.source}"')
    if args.uri:
        key = "uri" if (args.source or "") == "video" else "path"
        sets.append(f'source.params.{key}="{args.uri}"')
    if args.scenario:
        sets.append(f'source.params.scenario="{args.scenario}"')
    if args.model:
        if args.model == "simulated":
            sets += ['ai.model.kind="simulated"', "ai.enabled=true"]
        else:
            sets += ['ai.model.kind="onnx"', f'ai.model.params.path="{args.model}"', "ai.enabled=true"]
    if args.device:
        sets.append(f'device.profile="{args.device}"')
    if args.host:
        sets.append(f'gui.host="{args.host}"')
    if args.port:
        sets.append(f"gui.port={args.port}")
    if args.frames:
        sets.append(f"max_frames={args.frames}")
    if args.record:
        sets.append(f'record="{args.record}"')
    if args.fast:
        sets.append("realtime=false")
    return sets + list(args.set)


def _cmd_run(args) -> int:
    from .config import Config

    cfg = Config.load(args.config, _run_overrides(args))
    return _execute(cfg, gui=args.gui, open_browser=False)


def _cmd_demo(args) -> int:
    from .config import Config

    sets = [f'source.params.scenario="{args.scenario}"', 'ai.model.kind="simulated"', "ai.enabled=true",
            "device.simulate_thermal=true", f'gui.host="{args.host}"', f"gui.port={args.port}"]
    if args.device:
        sets.append(f'device.profile="{args.device}"')
    if args.scenario == "jitter":
        sets.append("background.stabilize=true")
    return _execute(Config.load(None, sets), gui=True, open_browser=not args.no_browser)


def _execute(cfg, gui: bool, open_browser: bool) -> int:
    from .pipeline.engine import Pipeline
    from .pipeline.runner import Runner

    pipeline, source = Pipeline.from_config(cfg)
    runner = Runner(pipeline, source, realtime=cfg.realtime, max_frames=cfg.max_frames, record=cfg.record)
    print(f"source   {source.info.name} ({source.info.modality}, {source.info.fps:g} fps)")
    print(f"device   {pipeline.profile.name}" + ("" if pipeline.profile.verified else " (profile not hardware-verified)"))
    if pipeline.model is not None:
        print(f"model    {pipeline.model.card.name} [{pipeline.model.card.backend}], {cfg.ai.mode} execution")
    if not gui:
        return _headless(runner)
    from .gui.server import ConsoleServer

    server = ConsoleServer(runner, cfg.gui)
    pipeline.capture_layers = True
    runner.start()
    print(f"console  {server.url}")
    if open_browser:
        import webbrowser
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    finally:
        runner.stop()
        pipeline.close()
    return 0


def _headless(runner) -> int:
    runner.start()
    last = 0.0
    try:
        while runner.stats.running or not runner.stats.finished:
            time.sleep(0.2)
            now = time.monotonic()
            if now - last >= 1.0:
                last = now
                _, res = runner.latest()
                if res is not None:
                    s = runner.stats
                    print(f"\rframe {res.index:6d}  {s.fps:6.1f} fps  {res.total_ms:6.2f} ms  "
                          f"L{res.level}  tracks {len(res.tracks):3d}  dropped {s.dropped}", end="", file=sys.stderr)
    finally:
        runner.stop()
        runner.pipeline.close()
    s = runner.stats
    print(f"\nprocessed {s.processed} of {s.frames_in} frames ({s.dropped} dropped behind real time, "
          f"{s.skipped} skipped by the governor)")
    if s.error:
        print(f"abksvd: error: {s.error}", file=sys.stderr)
        return 1
    return 0


def _pin_threads(args) -> None:
    """Fix BLAS thread counts before NumPy is imported: ``--threads``, else the device profile's.

    Oversubscribing a 4-core board (BLAS + model runtime + camera driver all
    spawning a thread per core) costs more than it gains; profiles state a sane
    budget. Variables the user already exported are respected.
    """
    threads = args.threads
    if threads is None:
        from .platform.profile import load_profile, tomllib   # TOML only: no NumPy yet
        name = args.device
        if name is None and getattr(args, "config", None) and tomllib and not args.config.endswith(".json"):
            with open(args.config, "rb") as fh:
                name = tomllib.load(fh).get("device", {}).get("profile")
        try:
            threads = load_profile(name or "auto").threads
        except (KeyError, OSError, ValueError):
            threads = 0
    for var in _THREAD_VARS:
        if threads and (args.threads or var not in os.environ):
            os.environ[var] = str(threads)


def _cmd_bench(args) -> int:
    from .eval.bench import environment, format_table, run

    w, h = (int(v) for v in args.size.lower().split("x"))
    sets = list(args.set) + ([f'device.profile="{args.device}"'] if args.device else [])
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    print(f"{environment()} | BLAS threads {os.environ.get('OMP_NUM_THREADS', 'default')}")
    rows = run(scenarios, args.frames, w, h, args.ai, overrides=sets)
    print(format_table(rows, args.ai))
    return 0


def _cmd_plugins(args) -> int:
    import abksvd.perception  # noqa: F401
    import abksvd.sensors  # noqa: F401
    from .registry import MODALITIES, MODELS, SOURCES

    for title, reg in (("sources", SOURCES), ("modalities", MODALITIES), ("models", MODELS)):
        print(f"{title}:")
        for info in reg.describe():
            mark = "ok " if info.available else "-- "
            extra = f"  ({info.reason})" if info.reason else ""
            origin = "" if info.origin == "builtin" else f"  [{info.origin}]"
            print(f"  {mark}{info.name:<20} {info.target}{origin}{extra}")
    return 0


def _cmd_device(args) -> int:
    from .platform import SysfsTelemetry, board_model, builtin_profiles, load_profile

    prof = load_profile(args.device)
    print(f"board    {board_model()}")
    print(f"profile  {prof.name}{'' if prof.verified else ' (not hardware-verified)'}: {prof.description}")
    print(f"limits   throttle {prof.throttle_c:.0f} C, resume {prof.resume_c:.0f} C, work grid <= {prof.max_pixels} cells")
    print("levels   " + " > ".join(f"L{i} {lv.name}" for i, lv in enumerate(prof.levels)))
    sample = SysfsTelemetry(prof.thermal_zones, prof.power_rails, prof.power_scale).read()
    fmt = lambda v, unit: "n/a" if v is None else f"{v:.1f} {unit}"  # noqa: E731
    print(f"now      temperature {fmt(sample.temp_c, 'C')}, power {fmt(sample.power_w, 'W')}, "
          f"load {fmt(None if sample.load is None else 100 * sample.load, '%')}")
    try:
        import onnxruntime as ort
        print(f"onnx     {ort.__version__}: {', '.join(ort.get_available_providers())}")
    except ImportError:
        print("onnx     not installed (pip install onnxruntime)")
    print(f"built-in profiles: {', '.join(sorted(builtin_profiles()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
