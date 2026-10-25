"""Benchmark: speed and quality on the synthetic scenarios, from one command.

    abksvd bench                         # all camera scenarios, math only
    abksvd bench --ai --threads 4        # with the simulated model, 4 BLAS threads

Quality is measured against ground truth after a warm-up (bootstrap) period;
speed is the pipeline's own processing time, excluding scene synthesis.
"""
from __future__ import annotations

import platform
import time
from dataclasses import dataclass

import numpy as np

from ..config import Config
from ..imaging import block_mean
from ..types import TrackState
from .metrics import MOTAccumulator, mask_scores, prf


@dataclass
class BenchRow:
    scenario: str
    frames: int
    grid: tuple[int, int]
    ms_mean: float
    ms_p95: float
    stage_ms: dict[str, float]
    pixel_f: float
    pixel_p: float
    pixel_r: float
    mota: float
    idf1: float
    id_switches: int
    fp_per_frame: float
    labelled: float           # share of matched confirmed tracks carrying a correct label (AI runs)


def run_scenario(scenario: str, frames: int = 600, width: int = 320, height: int = 240, ai: bool = False,
                 warmup: int = 90, seed: int = 7, overrides: list[str] | None = None) -> BenchRow:
    from ..pipeline.engine import Pipeline

    sets = [f'source.params={{scenario="{scenario}", frames={frames}, width={width}, height={height}, seed={seed}}}',
            "realtime=false", 'device.profile="generic"', "background.max_pixels=20000"]
    if scenario == "jitter":
        sets.append("background.stabilize=true")
    if ai:
        # Fixed (nominal) model costs: with learned costs the schedule follows measured latency,
        # so the benchmark's quality numbers would change with machine load (observed, R02).
        sets += ["ai.enabled=true", 'ai.model={kind="simulated", params={sleep=false}}',
                 "ai.scheduler.learn_costs=false"]
    pipe, source = Pipeline.from_config(Config.load(None, sets + list(overrides or [])))
    pipe.governor.pin(0)          # quality numbers must not depend on how fast this machine is
    pipe.capture_layers = True
    mot = MOTAccumulator()
    tp = fp = fn = 0
    times, stages = [], {}
    labelled = [0, 0]
    grid = (0, 0)
    try:
        for frame in source:
            res = pipe.process(frame)
            if res is None or frame.index < warmup:
                continue
            times.append(res.total_ms)
            for k, v in res.timings_ms.items():
                stages.setdefault(k, []).append(v)
            grid = res.scene.grid
            f = frame.meta["fg_mask"].shape[0] // grid[0]
            truth = block_mean(frame.meta["fg_mask"].astype(np.float32), f)[: grid[0], : grid[1]] > 0.5
            a, b, c = mask_scores(res.layers["foreground"] > 0, truth)
            tp, fp, fn = tp + a, fp + b, fn + c
            gt = [(o["id"], o["bbox"]) for o in frame.meta["objects"]]
            hyp = [(t.id, t.bbox) for t in res.tracks if t.state in (TrackState.CONFIRMED, TrackState.COASTING)]
            mot.update(gt, hyp)
            if ai:
                labels = {o["id"]: o["label"] for o in frame.meta["objects"]}
                for g, h in mot._last.items():
                    tr = next((t for t in res.tracks if t.id == h), None)
                    if tr is not None and tr.label is not None:
                        labelled[0] += tr.label == labels.get(g)
                        labelled[1] += 1
    finally:
        pipe.close()
    p, r, fm = prf(tp, fp, fn)
    arr = np.array(times) if times else np.zeros(1)
    return BenchRow(scenario, len(times), grid, float(arr.mean()), float(np.percentile(arr, 95)),
                    {k: float(np.mean(v)) for k, v in stages.items()}, fm, p, r, mot.mota, mot.idf1,
                    mot.id_switches, mot.fp / max(mot.frames, 1), labelled[0] / max(labelled[1], 1))


def environment() -> str:
    return f"{platform.machine()} | {platform.system()} {platform.release()} | Python {platform.python_version()} " \
           f"| NumPy {np.__version__}"


def run(scenarios: list[str], frames: int, width: int, height: int, ai: bool,
        overrides: list[str] | None = None) -> list[BenchRow]:
    rows = []
    for sc in scenarios:
        t0 = time.perf_counter()
        rows.append(run_scenario(sc, frames, width, height, ai, overrides=overrides))
        rows[-1].stage_ms["wall_s"] = time.perf_counter() - t0
    return rows


def format_table(rows: list[BenchRow], ai: bool) -> str:
    head = f"{'scenario':<12} {'grid':>8} {'ms/frame':>9} {'p95':>6} {'fps':>6} {'pix-F':>6} " \
           f"{'MOTA':>6} {'IDF1':>6} {'IDSW':>5} {'FP/fr':>6}" + (f" {'label':>6}" if ai else "")
    lines = [head, "-" * len(head)]
    for r in rows:
        line = (f"{r.scenario:<12} {r.grid[1]:>3}x{r.grid[0]:<4} {r.ms_mean:>9.2f} {r.ms_p95:>6.2f} "
                f"{1000.0 / max(r.ms_mean, 1e-9):>6.0f} {r.pixel_f:>6.3f} {r.mota:>6.3f} {r.idf1:>6.3f} "
                f"{r.id_switches:>5d} {r.fp_per_frame:>6.2f}")
        if ai:
            line += f" {r.labelled:>6.2f}"
        lines.append(line)
    stages = sorted({k for r in rows for k in r.stage_ms if k != "wall_s"})
    lines.append("")
    lines.append("mean stage time (ms): " + ", ".join(
        f"{k} {np.mean([r.stage_ms.get(k, 0.0) for r in rows]):.2f}" for k in stages))
    return "\n".join(lines)
