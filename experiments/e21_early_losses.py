"""E21 (J13): what loses a stopped pixel before its release?

Repeats the no-feedback runs of E11 and E15 (masks must equal the archived ones) and classifies, for every pixel-run of
E11 that is lost for 5 consecutive frames at ages 31-90, the state of its grid cell in the first lost frame:
released early, threshold (noise map), filter, fit. Definitions: paper/steps/J13_gain_and_semantics.md.

E22, in the same pass: the time from the first frame in which a foreground pixel is learned raw to its loss, against the
response of the model logged by E18 (``e18_real_response.py --run`` must have been run).

    python experiments/e21_early_losses.py --data <data root with cdnet2014/ and lasiesta/>
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code" / "abksvd-rpca" / "src"))
import j11_analyse as ja  # noqa: E402
import j11_runs as jr  # noqa: E402
from abksvd.config import Config  # noqa: E402
from abksvd.core.subspace import RobustSubspace  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from abksvd.pipeline import background as bgm  # noqa: E402
from abksvd.pipeline.engine import Pipeline  # noqa: E402

OUT = HERE / "results" / "e21"
CLASSES = ("released early", "threshold", "filter", "fit")
CAUSES = ("clock", "size", "ghost", "illumination")
CLIP, MEMORY = 8.0, 150.0


def screen_reason(bg, det) -> int:
    """Which rule of BackgroundModel.screen rejects this blob (index into CAUSES)."""
    st, f, (gh, gw) = bg._last, bg._factor, bg._grid
    if det.area > bg.config.max_object_fraction * gh * gw * f * f:
        return 1
    x0, y0, x1, y1 = det.bbox
    c0, c1 = max(int(x0 / f) - 1, 0), min(int(math.ceil(x1 / f)) + 1, gw)
    r0, r1 = max(int(y0 / f) - 1, 0), min(int(math.ceil(y1 / f)) + 1, gh)
    b, x = st.background[r0:r1, c0:c1], st.signal[r0:r1, c0:c1]
    ghost = bgm._outline_step(b) > bg.config.ghost_ratio * max(bgm._outline_step(x), 3.0 * st.sigma)
    return 2 if ghost else 3


def threshold_time(gamma: np.ndarray) -> np.ndarray:
    """Frames until a constant residual gamma (global noise units) falls below kappa_det times the noise map; inf: never."""
    g2 = np.asarray(gamma, float) ** 2
    share = (g2 / ja.KDET ** 2 - 1.0) / (np.minimum(g2, CLIP ** 2) - 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(share >= 1.0, np.inf, -MEMORY * np.log1p(-np.minimum(share, 1.0)))


def work(args):
    warnings.filterwarnings("ignore")
    video, runs, logs, tag = args
    cfg_file, overrides = jr.variant_spec("OFFlog", "")
    src = {"path": os.path.join(video.path, "input").replace("\\", "/"), "pattern": jr.input_pattern(video),
           "fps": jr.FPS}
    params = "{" + ", ".join(f"{k}={json.dumps(v)}" for k, v in src.items()) + "}"
    cfg = Config.load(str(jr.CONFIGS / cfg_file), ['source.kind="images"', f"source.params={params}", "realtime=false",
                                                   'device.profile="generic"', *overrides])
    learned_raw: list = [None]
    update = RobustSubspace.update

    def logged_update(self, x, proj, protect=None, raw=None):
        learned_raw[0] = None if raw is None else raw.copy()
        return update(self, x, proj, protect, raw)

    RobustSubspace.update = logged_update
    screen = bgm.BackgroundModel.screen
    cause_map: list = [None]                       # per grid cell: the rule that released it last

    def logged_screen(self, detections):
        real, errors = screen(self, detections)
        if cause_map[0] is None or cause_map[0].shape != tuple(self._grid):
            cause_map[0] = np.zeros(self._grid, np.int8)
        f, (gh, gw) = self._factor, self._grid
        for det in errors:
            x0, y0, x1, y1 = det.bbox
            c0, c1 = max(int(x0 / f) - 1, 0), min(int(math.ceil(x1 / f)) + 1, gw)
            r0, r1 = max(int(y0 / f) - 1, 0), min(int(math.ceil(y1 / f)) + 1, gh)
            cause_map[0][r0:r1, c0:c1] = screen_reason(self, det)
        return real, errors

    bgm.BackgroundModel.screen = logged_screen
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    pipe.capture_layers = True
    z = np.load(pathlib.Path(logs) / "e11" / f"{video.name}.npz")
    by_start = {int(s): (z["pix"][z["start"] == s], z["contrast"][z["start"] == s]) for s in np.unique(z["start"])}
    arch = pathlib.Path(runs) / "j11_OFFlog" / video.category / video.name
    age = gam = miss = cls = early = rel = buf = None
    start_f = gam_r = run_miss = None             # E22: first raw frame, its contrast, misses since then
    e22 = []                                      # (release frame, contrast, raw updates until the loss)
    censored = 0
    prev_cause = None
    same = diff = units = 0
    counts = np.zeros(len(CLASSES), np.int64)
    causes = np.zeros(len(CAUSES), np.int64)      # of the runs in class "released early"
    why = None                                    # what started the raw learning of the pixel's run
    meas_t, pred_t = [], []
    for frame in source:
        i = frame.index + 1
        if i > video.last:
            break
        learned_raw[0] = None
        res = pipe.process(frame)
        shape = np.asarray(frame.data).shape[:2]
        fac = pipe.background.factor
        fg = res.layers["foreground"] > 0
        b = cdnet.upsample_mask(fg, fac, shape)
        a = cdnet.as_binary(cdnet._read_png(str(arch / f"bin{i:06d}.png"))) == 255
        same, diff = (same + 1, diff) if np.array_equal(a, b) else (same, diff + 1)
        g = cdnet._read_png(video.gt_file(i))
        g = g[..., 0] if g.ndim == 3 else g
        if age is None:
            age = np.zeros(g.shape, np.int32)
            gam = np.full(g.shape, np.nan, np.float32)
            miss = np.zeros(g.shape, np.int32)
            cls = np.zeros(g.shape, np.int8)
            early = np.zeros(g.shape, bool)
            rel = np.zeros(g.shape, bool)
            why = np.zeros(g.shape, np.int8)
            buf = np.full((15,) + g.shape, np.nan, np.float32)
            start_f = np.full(g.shape, -1, np.int32)
            gam_r = np.zeros(g.shape, np.float32)
            run_miss = np.zeros(g.shape, np.int32)
        mot = g == cdnet.MOTION
        ended = (age > 0) & ~mot
        gam[ended], miss[ended], early[ended], rel[ended] = np.nan, 0, False, False
        censored += int((ended & (start_f >= 0)).sum())
        start_f[ended] = -1
        age = np.where(mot, age + 1, 0)
        if i - 29 in by_start:
            pix, c = by_start[i - 29]
            gam.flat[pix] = c
        st = pipe.background._last
        track = st is not None and st.phase == "tracking"
        if track:
            e = jr.upsample_float(np.abs(np.asarray(st.residual, np.float32)) / float(st.sigma), fac, g.shape)
            s = jr.upsample_float(np.asarray(st.scale, np.float32) * np.ones(st.residual.shape, np.float32)
                                  / float(st.sigma), fac, g.shape)
            k = age - 16
            sel = (k >= 0) & (k < 15)
            rr, cc = np.nonzero(sel)
            buf[k[sel], rr, cc] = e[sel]
        if track and i >= video.first:
            valid = mot & (age >= 31) & (age <= ja.T_REL) & np.isfinite(gam) & (gam > ja.KDET)
            lost = valid & ~b
            first = lost & (miss == 0)
            if first.any():
                c = np.where(rel, 0, np.where(e < ja.KDET, 3, np.where(e < ja.KDET * s, 1, 2)))
                cls[first] = c[first]
            miss = np.where(lost, miss + 1, 0)
            new = lost & (miss == 5) & ~early
            if new.any():
                early |= new
                counts += np.bincount(cls[new], minlength=len(CLASSES))
                causes += np.bincount(why[new & (cls == 0)], minlength=len(CAUSES))
                thr = new & (cls == 1)
                if thr.any():
                    rr, cc = np.nonzero(thr)
                    g0 = np.nanmedian(buf[:, rr, cc], axis=0)
                    meas_t.append((age[thr] - 4).astype(np.float32))      # age at the first lost frame
                    pred_t.append(threshold_time(g0).astype(np.float32))
            units += int((valid & (age == ja.T_REL)).sum())
        act = mot & (start_f >= 0)                  # E22: pixels being learned; the loss is the first of 5 misses
        run_miss = np.where(act & ~b, run_miss + 1, 0)
        done = run_miss == 5
        if done.any():
            e22.append(np.column_stack([start_f[done], gam_r[done], (i - 1) - 4 - start_f[done]]))
            start_f[done] = -1
            run_miss[done] = 0
        raw = learned_raw[0]
        if raw is not None:                         # learned raw in this frame: counts from the next frame on
            rw = mot & (jr.upsample_float(raw.reshape(pipe.background.grid).astype(np.float32), fac, g.shape) > 0)
            if track and i >= video.first:
                new = rw & ~rel & b & (e >= ja.KDET * s)
                start_f[new] = i - 1                # 0-based frame of the first raw update
                gam_r[new] = (e / s)[new]
            start = rw & ~rel
            if start.any():
                cm = np.zeros(pipe.background.grid, np.int8) if prev_cause is None else prev_cause
                why[start] = jr.upsample_float(cm, fac, g.shape)[start]
            rel |= rw
        if cause_map[0] is not None:                # rules fire after the update: they act from the next frame on
            prev_cause = cause_map[0].copy()
            cause_map[0][pipe.background._age == 0] = 0
    pipe.close()
    RobustSubspace.update = update
    bgm.BackgroundModel.screen = screen
    m = np.concatenate(meas_t) if meas_t else np.zeros(0)
    p = np.concatenate(pred_t) if pred_t else np.zeros(0)
    return tag, video.name, {"same": same, "diff": diff, "units": units, "counts": counts.tolist(), "causes": causes.tolist(),
                             "thr_measured": m, "thr_predicted": p, "e22": predict22(e22, tag, video.name, logs),
                             "censored": censored}


def predict22(rows, tag, name, logs) -> np.ndarray:
    """Columns: contrast, measured, vector and scalar prediction (raw updates until the loss; -1: never)."""
    if not rows:
        return np.zeros((0, 4))
    r = np.concatenate(rows)
    t_r, gam, meas = r[:, 0].astype(int), r[:, 1], r[:, 2]
    resid = np.load(HERE / "results" / "e18" / f"{tag}_{name}.npz")["resid"].astype(np.float32)
    below = np.nan_to_num(resid[t_r], nan=0.0) * gam[:, None] < ja.KDET      # nan: after the end of the video or a reset
    vec = np.where(below.any(axis=1), below.argmax(axis=1), -1)
    lev = np.load(pathlib.Path(logs) / "e11" / f"{name}.npz")["lev"]
    scal = np.log(gam / ja.KDET) / -math.log(1.0 - float(np.nanmean(lev)))
    return np.column_stack([gam, meas, vec, scal])


def score22(d: np.ndarray) -> dict:
    out = {"units": int(len(d)), "contrast_median": float(np.median(d[:, 0])), "measured_median": float(np.median(d[:, 1]))}
    for j, k in ((2, "vector"), (3, "scalar")):
        ratio = (np.maximum(d[:, j], 0) + 1) / (d[:, 1] + 1)
        out[k] = {"median": float(np.median(d[:, j])), "median_ratio": float(np.median(ratio)),
                  "within_x2": float(np.mean((ratio <= 2) & (ratio >= 0.5))),
                  "within3": float(np.mean(np.abs(d[:, j] - d[:, 1]) <= 3))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    data = pathlib.Path(args.data)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for tag, root, logs, cats in (("iom", "cdnet2014", HERE / "results" / "j11", [ja.IOM]),
                                  ("las", "lasiesta", HERE / "results" / "j12" / "lasiesta", None)):
        ds = data / root / "dataset"
        cats = cats or sorted(p.name for p in ds.iterdir() if p.is_dir())
        jobs += [(v, data / root / "runs", logs, tag) for v in cdnet.list_videos(str(ds), cats)]
    jobs.sort(key=lambda j: -j[0].last)
    with Pool(args.workers, maxtasksperchild=1) as pool:
        res = list(pool.imap_unordered(work, jobs))
    out = {"classes": CLASSES, "masks_different": sum(r["diff"] for _, _, r in res),
           "masks_same": sum(r["same"] for _, _, r in res)}
    for tag in ("iom", "las"):
        rs = {n: r for t, n, r in res if t == tag}
        c = np.sum([r["counts"] for r in rs.values()], axis=0)
        d22 = np.concatenate([r["e22"] for r in rs.values()])
        out[f"e22_{tag}"] = {**score22(d22), "censored": sum(r["censored"] for r in rs.values()),
                             "per_video": {n: score22(r["e22"]) for n, r in rs.items() if len(r["e22"])}}
        np.savez_compressed(OUT / f"e22_{tag}.npz", d=d22.astype(np.float32))
        m = np.concatenate([r["thr_measured"] for r in rs.values()])
        p = np.concatenate([r["thr_predicted"] for r in rs.values()])
        fin = np.isfinite(p)
        out[tag] = {"units": sum(r["units"] for r in rs.values()), "early": int(c.sum()), "counts": c.tolist(),
                    "share": (c / c.sum()).tolist() if c.sum() else None,
                    "causes": dict(zip(CAUSES, np.sum([r["causes"] for r in rs.values()], axis=0).tolist())),
                    "thr_runs": int(m.size), "thr_measured_median": float(np.median(m)) if m.size else None,
                    "thr_predicted_median": float(np.median(p)) if m.size else None,
                    "thr_never_predicted": float(np.mean(~fin)) if m.size else None,
                    "thr_within_x2": float(np.mean((p / m <= 2) & (m / np.maximum(p, 1e-9) <= 2))) if m.size else None,
                    "per_video": {n: {"units": r["units"], "counts": r["counts"]} for n, r in rs.items() if sum(r["counts"])}}
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
