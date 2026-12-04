"""E18 (J13 §3): the release prediction on real video with the gain between frames, and recall of the intact pixel-runs.

Step 1 (``--run``) repeats the no-feedback runs of E11 and E15 and logs, for every frame, the scores, the counted rank and
the core of the incremental SVD update. For a pixel whose learned value is offset by dc, the row of the basis changes by

    du_new = du M + (dc - du.p) b ,      M = Q[:k], b = Q[k] / rho, p = U'c

(Q: left singular vectors of the core, rho: norm of the new column's residual), and its fit by du[:r].v. This is the recursion of
Lemma 2 in the model's own, rotating basis. Masks are compared with the archived ones and not stored.

Step 2 (``--analyse``) gives every release time t_r the response of the fit to a unit offset learned raw from t_r on, and from it the age at
which a pixel-run of contrast gamma is predicted lost. Measured recall by age is reported over all pixel-runs and over the intact ones (not
lost for 5 consecutive frames at ages 31-90).

    python experiments/e18_real_response.py --run --analyse --data <data root with cdnet2014/ and lasiesta/>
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
import time  # noqa: E402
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
from abksvd.pipeline.engine import Pipeline  # noqa: E402

OUT = HERE / "results" / "e18"
KMAX = 6
NMAX = 1800


def record(log: list) -> None:
    """Replace the SVD update by itself plus logging (same operations in the same order)."""

    def _isvd(self, c):
        k = self.U.shape[1]
        cn = float(np.linalg.norm(c))
        if k == 0:
            if cn > 0.0:
                self.U = (c / cn).reshape(-1, 1).astype(self.dtype)
                self.s = np.array([cn])
            log.append(("reset",))
            return
        f = np.sqrt(self.forgetting)
        p = self.U.T @ c
        q = c - self.U @ p
        rho = float(np.linalg.norm(q))
        grow = rho > 1e-7 * max(cn, self.s[0])
        core = np.zeros((k + 1, k + 1) if grow else (k, k + 1))
        core[:k, :k] = np.diag(f * self.s)
        core[:k, k] = p
        if grow:
            core[k, k] = rho
        Uk, sk, _ = np.linalg.svd(core, full_matrices=False)
        keep = min(self.rank_max, sk.size)
        Uk = Uk[:, :keep].astype(self.dtype)
        U_new = self.U @ Uk[:k]
        if grow:
            U_new += np.outer(q / rho, Uk[k])
        self.U = U_new
        self.s = sk[:keep]
        log.append(("up", Uk[:k].astype(np.float64), (Uk[k] / rho if grow else np.zeros(keep)).astype(np.float64),
                    p.astype(np.float64)))

    def _orthonormalise(self):
        if self.U.shape[1] == 0:
            return
        Q, R = np.linalg.qr(self.U.astype(np.float64))
        Ur, sr, _ = np.linalg.svd(R * self.s[: R.shape[1]], full_matrices=False)
        self.U = (Q @ Ur).astype(self.dtype)
        self.s = sr
        log.append(("qr", np.linalg.solve(R, Ur)))

    project = RobustSubspace.project

    def logged_project(self, x, protect=None):
        pr = project(self, x, protect)
        log.append(("fit", np.asarray(pr.coeffs, np.float64)))
        return pr

    RobustSubspace._isvd = _isvd
    RobustSubspace._orthonormalise = _orthonormalise
    RobustSubspace.project = logged_project


def run(args):
    warnings.filterwarnings("ignore")
    video, runs, tag = args
    cfg_file, overrides = jr.variant_spec("OFFlog", "")
    src = {"path": os.path.join(video.path, "input").replace("\\", "/"), "pattern": jr.input_pattern(video),
           "fps": jr.FPS}
    params = "{" + ", ".join(f"{k}={json.dumps(v)}" for k, v in src.items()) + "}"
    cfg = Config.load(str(jr.CONFIGS / cfg_file), ['source.kind="images"', f"source.params={params}", "realtime=false",
                                                   'device.profile="generic"', *overrides])
    log: list = []
    record(log)
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    pipe.capture_layers = True
    arch = pathlib.Path(runs) / "j11_OFFlog" / video.category / video.name
    frames: list[list] = []
    same = diff = 0
    shape = None
    for frame in source:
        idx = frame.index + 1
        if idx > video.last:
            break
        log.clear()
        res = pipe.process(frame)
        if shape is None:
            shape = np.asarray(frame.data).shape[:2]
        fg = res.layers["foreground"] > 0 if res is not None else np.zeros((1, 1), bool)
        mask = cdnet.upsample_mask(fg, pipe.background.factor, shape)
        a = cdnet.as_binary(cdnet._read_png(str(arch / f"bin{idx:06d}.png"))) == 255
        same, diff = (same + 1, diff) if np.array_equal(a, mask) else (same, diff + 1)
        frames.append(list(log))
    pipe.close()
    M = responses(frames)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{tag}_{video.name}.npz", resid=M.astype(np.float16))
    return tag, video.name, same, diff


def responses(frames) -> np.ndarray:
    """resid[t_r, n]: smallest |1 - response| seen so far, before the (n+1)-th raw update of a pixel released at frame t_r."""
    T = len(frames)
    R = np.full((T, min(NMAX, T)), np.nan, np.float32)
    D = np.zeros((0, 0))                       # loading differences of the active releases (one row per release time)
    start = 0                                  # release time of the first row of D
    lowest = np.ones(T, np.float32)
    for t, ev in enumerate(frames):
        fit = next((e[1] for e in ev if e[0] == "fit"), None)
        if fit is None or not any(e[0] == "up" for e in ev):      # bootstrap or scene change: no model of the old kind
            D, start = np.zeros((0, 0)), t + 1
            continue
        up_seen = False
        for e in ev:
            if e[0] == "fit":
                k = next(x[1].shape[0] for x in ev if x[0] == "up")
                if D.size == 0:
                    D = np.zeros((0, k))
                    start = t
                D = np.vstack([D, np.zeros((1, D.shape[1]))])     # the pixel released at this frame starts at zero
                lo = max(start, t - R.shape[1] + 1)
                if lo > start:
                    D, start = D[lo - start:], lo
                r = e[1].size
                resid = np.abs(1.0 - D[:, :r] @ e[1])
                rel = np.arange(start, t + 1)
                lowest[rel] = np.minimum(lowest[rel], resid)
                R[rel, t - rel] = lowest[rel]
            elif e[0] == "up":
                up_seen = True
                _, Mk, b, p = e
                D = D @ Mk + np.outer(1.0 - D @ p, b)
            elif e[0] == "qr" and up_seen:
                D = D @ e[1]
    return R


def analyse_video(args):
    video, runs, logs, tag = args
    z = np.load(pathlib.Path(logs) / "e11" / f"{video.name}.npz")
    resid = np.load(OUT / f"{tag}_{video.name}.npz")["resid"].astype(np.float32)
    hbar = float(np.nanmean(z["lev"]))
    rate = -math.log(1.0 - hbar)
    by_start = {int(s): (z["pix"][z["start"] == s], z["contrast"][z["start"] == s]) for s in np.unique(z["start"])}
    mdir = pathlib.Path(runs) / "j11_OFFlog" / video.category / video.name
    nb = len(ja.AGE_BINS_S) - 1
    acc = {g: {k: np.zeros(nb) for k in ("n", "detected", "vector", "scalar")} for g in ("all", "intact")}
    age = gam = miss = early = None
    units = intact_units = 0
    for i in range(1, video.last + 1):
        g = cdnet._read_png(video.gt_file(i))
        g = g[..., 0] if g.ndim == 3 else g
        if age is None:
            age = np.zeros(g.shape, np.int64)
            gam = np.full(g.shape, np.nan, np.float32)
            miss = np.zeros(g.shape, np.int32)
            early = np.zeros(g.shape, bool)
        mot = g == cdnet.MOTION
        ended = (age > 0) & ~mot
        gam[ended], miss[ended], early[ended] = np.nan, 0, False
        age = np.where(mot, age + 1, 0)
        if i - 29 in by_start:
            pix, c = by_start[i - 29]
            gam.flat[pix] = c
        if i < video.first:
            continue
        b = cdnet.as_binary(cdnet._read_png(str(mdir / f"bin{i:06d}.png"))) == 255
        valid = mot & (age >= 31) & np.isfinite(gam) & (gam > ja.KDET)
        miss = np.where(valid & ~b, miss + 1, 0)
        early |= valid & (age <= ja.T_REL) & (miss >= 5)
        if not valid.any():
            continue
        a, gm, det, ok_run = age[valid], gam[valid], b[valid], ~early[valid]
        units += int((a == ja.T_REL).sum())
        intact_units += int(((a == ja.T_REL) & ok_run).sum())
        scalar = ja.T_REL + np.log(gm / ja.KDET) / rate > a
        n = a - (ja.T_REL + 1)                       # raw updates made before this frame
        vec = np.ones(a.size, bool)
        rel = n >= 1
        t_r = i - 1 - n[rel]                         # 0-based frame of the first raw update
        nn = n[rel]
        bad = nn >= resid.shape[1]
        val = np.where(bad, 0.0, resid[t_r, np.minimum(nn, resid.shape[1] - 1)])
        vec[rel] = gm[rel] * np.where(np.isnan(val), 0.0, val) >= ja.KDET
        k = np.searchsorted(ja.AGE_BINS_S, a / ja.FPS, side="right") - 1
        good = (k >= 0) & (k < nb)
        for name, sel in (("all", good), ("intact", good & ok_run & (a >= ja.T_REL))):
            np.add.at(acc[name]["n"], k[sel], 1)
            np.add.at(acc[name]["detected"], k[sel], det[sel])
            np.add.at(acc[name]["vector"], k[sel], vec[sel])
            np.add.at(acc[name]["scalar"], k[sel], scalar[sel])
    # response time: raw updates until the fit has closed half of a unit offset, median over release times
    half = np.array([np.argmax(row <= 0.5) if np.any(row <= 0.5) else np.nan for row in resid])
    return tag, video.name, {"hbar": hbar, "units": units, "intact_units": intact_units,
                             "half_response_frames": float(np.nanmedian(half)) if np.isfinite(half).any() else None,
                             "half_scalar_frames": math.log(2) / rate,
                             "acc": {g: {k: v.tolist() for k, v in d.items()} for g, d in acc.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    data = pathlib.Path(args.data)
    sets = [("iom", data / "cdnet2014" / "dataset", data / "cdnet2014" / "runs", HERE / "results" / "j11", [ja.IOM]),
            ("las", data / "lasiesta" / "dataset", data / "lasiesta" / "runs", HERE / "results" / "j12" / "lasiesta", None)]
    vids = []
    for tag, ds, runs, logs, cats in sets:
        cats = cats or sorted(p.name for p in ds.iterdir() if p.is_dir())
        for v in cdnet.list_videos(str(ds), cats):
            if not args.only or v.name in args.only:
                vids.append((tag, v, runs, logs))
    started = time.time()
    if args.run:
        with Pool(args.workers, maxtasksperchild=1) as pool:
            jobs = sorted([(v, runs, tag) for tag, v, runs, _ in vids], key=lambda j: -j[0].last)
            rep = {}
            for tag, name, same, diff in pool.imap_unordered(run, jobs):
                rep[f"{tag}_{name}"] = [same, diff]
                print(tag, name, "masks same", same, "different", diff, f"({time.time() - started:.0f} s)", flush=True)
        if not args.only:
            (OUT / "reproduction.json").write_text(json.dumps(rep, indent=1))
    if args.analyse:
        with Pool(args.workers) as pool:
            res = pool.map(analyse_video, [(v, runs, logs, tag) for tag, v, runs, logs in vids])
        out = {}
        for tag in ("iom", "las"):
            d = {n: r for t, n, r in res if t == tag}
            if not d:
                continue
            pooled = {g: {k: np.sum([r["acc"][g][k] for r in d.values()], axis=0) for k in ("n", "detected", "vector", "scalar")}
                      for g in ("all", "intact")}
            out[tag] = {"units": sum(r["units"] for r in d.values()), "intact_units": sum(r["intact_units"] for r in d.values()),
                        "bins_s": [b if math.isfinite(b) else None for b in ja.AGE_BINS_S],
                        **{g: {"n": p["n"].tolist(), **{k: [x / m if m else None for x, m in zip(p[k], p["n"])]
                                                       for k in ("detected", "vector", "scalar")}} for g, p in pooled.items()},
                        "per_video": d}
            print(tag, json.dumps({k: v for k, v in out[tag].items() if k != "per_video"}, indent=1))
            print({n: (round(r["hbar"], 3), r["half_response_frames"], round(r["half_scalar_frames"], 1)) for n, r in d.items()})
        (OUT / "analysis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
