"""J12 §3 (E15, LASIESTA) and §4 (E16, SBM-RGBD): analysis of the clean stopped-object tests.

Definitions are those of paper/steps/J12_v2_completion.md; nothing is tuned here. Mask folders are
all addressed relative to one data root:

    <root>/runs/j11_<variant>/<category>/<video>/        ours (experiments/j12_clean_runs.py)
    <root>/baselines/20000/<method>_native/...           authors' rule
    <root>/baselines/80000/<method>_native/...           80 000 cells, before post-processing
    <root>/baselines/80000post/<method>/...              written here: the 5x5 majority filter on the grid

    python experiments/j12_clean_analyse.py --root <lasiesta> --results experiments/results/j12/lasiesta
    python experiments/j12_clean_analyse.py --root <sbmrgbd> --results experiments/results/j12/sbmrgbd \
        --no-events --skip norst:Bootstrapping incpcp:Bootstrapping
    python experiments/j12_clean_analyse.py --root <sbmrgbd> --results experiments/results/j12/sbmrgbd_im \
        --no-events --categories IntermittentMotion

--skip method:category (J12 §4 amendment 2): a baseline deliberately not run on a category; its
scores cover the other videos, and every comparison is made over the videos both methods have.

Writes <results>/analysis.json and per_video.csv.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code" / "abksvd-rpca" / "src"))
import j11_analyse  # noqa: E402
import j11_events  # noqa: E402
from abksvd.detect.components import majority  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402
from PIL import Image  # noqa: E402

OURS = ("OFFlog", "V0", "V2log", "DONLY", "V5")
BASE = ("grasta", "norst", "orpca", "incpcp")
CELLS_EQ = 80000
MEDIAN = 5


def methods(root: pathlib.Path, extra=()) -> dict[str, str]:
    """Method name -> mask folder relative to root (only folders that exist)."""
    out = {}
    for v in (*OURS, *extra):
        out[v] = f"runs/j11_{v}"
    for m in BASE:
        out[f"{m}_auth"] = f"baselines/20000/{m}_native"
        out[f"{m}_eq"] = f"baselines/80000post/{m}"
    return {k: p for k, p in out.items() if (root / p).is_dir() or p.startswith("baselines/80000post")}


def post_one(args):
    """E14's post-processing: grid mask from every f-th pixel (round trip checked), 5x5 majority."""
    video, src, dst = args
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    if not (src / f"bin{video.last:06d}.png").exists():      # run absent or still being written
        return video.name, None
    if (dst / f"bin{video.last:06d}.png").exists():
        return video.name, 0
    dst.mkdir(parents=True, exist_ok=True)
    bad = 0
    f = None
    for i in range(video.first, video.last + 1):
        m = cdnet.as_binary(cdnet._read_png(str(src / f"bin{i:06d}.png"))) == 255
        if f is None:
            H, W = m.shape
            f = max(1, math.ceil(math.sqrt(H * W / CELLS_EQ)))
            h, w = H // f, W // f
        grid = m[0:h * f:f, 0:w * f:f]
        bad += int(not np.array_equal(cdnet.upsample_mask(grid, f, (H, W)), m))
        cdnet.write_mask(str(dst / f"bin{i:06d}.png"), cdnet.upsample_mask(majority(grid, MEDIAN), f, (H, W)))
    return video.name, bad


def static_periods(video) -> list[dict]:
    p = pathlib.Path(video.path) / "static_periods.json"
    return json.loads(p.read_text()) if p.exists() else []


def score_one(args):
    """Confusion matrix over the temporal ROI and, where labelled, recall on static-object pixels."""
    video, root, rel = args
    mdir = pathlib.Path(root) / rel / video.category / video.name
    if not (mdir / f"bin{video.last:06d}.png").exists():
        return video.name, rel, None
    cm = cdnet.evaluate_video(video, str(mdir))
    per = []
    for p in static_periods(video):
        n = p["end"] - p["start"] + 1
        third = p["start"] + n - max(1, n // 3)
        tot = {"all": [0, 0], "last_third": [0, 0]}
        series = []
        for i in range(max(p["start"], video.first), p["end"] + 1):
            st = cdnet._read_png(str(pathlib.Path(video.path) / "static" / f"st{i:06d}.png")) == 255
            b = cdnet.as_binary(cdnet._read_png(str(mdir / f"bin{i:06d}.png"))) == 255
            hit, cnt = int((b & st).sum()), int(st.sum())
            series.append((i, hit, cnt))
            tot["all"][0] += hit
            tot["all"][1] += cnt
            if i >= third:
                tot["last_third"][0] += hit
                tot["last_third"][1] += cnt
        per.append({"object": p["object"], "start": p["start"], "end": p["end"], **tot, "series": series})
    return video.name, rel, {"cm": cm.tolist(), "static": per}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-events", action="store_true", help="ground truth is not complete (SBM-RGBD)")
    ap.add_argument("--categories", nargs="*", help="score only these categories (default: all)")
    ap.add_argument("--extra", nargs="*", default=[], help="more runs/j11_<name> folders (E19: SEM SEMdef)")
    ap.add_argument("--skip", nargs="*", default=[], help="method:category pairs not run by design")
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    res = pathlib.Path(args.results)
    ds = root / "dataset"
    cats = sorted(p.name for p in ds.iterdir() if p.is_dir())
    if args.categories:
        assert set(args.categories) <= set(cats), args.categories
        cats = sorted(args.categories)
    skip = {}
    for item in args.skip:
        m, c = item.split(":")
        assert m in BASE and c in cats, item
        skip.setdefault(m, set()).add(c)
    videos = cdnet.list_videos(str(ds), cats)
    out: dict = {"videos": len(videos), "categories": cats,
                 "skipped": {m: sorted(c) for m, c in skip.items()}}

    with Pool(args.workers) as pool:
        jobs = [(v, root / "baselines" / "80000" / f"{m}_native" / v.category / v.name,
                 root / "baselines" / "80000post" / m / v.category / v.name) for m in BASE for v in videos]
        rt = pool.map(post_one, jobs)
        out["post_roundtrip_bad_frames"] = int(sum(b for _, b in rt if b is not None))
        meth = methods(root, args.extra)
        meth = {k: p for k, p in meth.items() if (root / p).is_dir()}
        rows = pool.map(score_one, [(v, str(root), p) for p in meth.values() for v in videos])
    by = {}
    for name, rel, r in rows:
        if r is not None:
            by.setdefault(rel, {})[name] = r
    inv = {p: k for k, p in meth.items()}
    keyof = {v.name: (v.category, v.name) for v in videos}
    F, RP, static = {}, {}, {}
    for rel, d in by.items():
        m = inv[rel]
        want = {v.name for v in videos if v.category not in skip.get(m.split("_")[0], ())}
        if not want <= set(d):
            out.setdefault("incomplete", {})[m] = len(d)
            continue
        d = {n: r for n, r in d.items() if n in want}
        F[m] = {keyof[n]: j11_analyse.fmeas(*r["cm"][:3]) for n, r in d.items()}
        RP[m] = {keyof[n]: (r["cm"][0] / (r["cm"][0] + r["cm"][2]) if r["cm"][0] + r["cm"][2] else 0.0,
                            r["cm"][0] / (r["cm"][0] + r["cm"][1]) if r["cm"][0] + r["cm"][1] else 0.0)
                 for n, r in d.items()}
        periods = [(n, p) for n, r in d.items() for p in r["static"]]
        if periods:
            pooled = {k: [sum(p[k][0] for _, p in periods), sum(p[k][1] for _, p in periods)]
                      for k in ("all", "last_third")}
            static[m] = {"per_period": {f"{n}#{p['object']}": {k: p[k][0] / p[k][1] if p[k][1] else None
                                                               for k in ("all", "last_third")}
                                        for n, p in periods},
                         "pooled": {k: v[0] / v[1] if v[1] else None for k, v in pooled.items()}}
    out["F_mean"] = {m: float(np.mean(list(f.values()))) for m, f in F.items()}
    out["F_videos"] = {m: len(f) for m, f in F.items()}
    out["R_mean"] = {m: float(np.mean([v[0] for v in rp.values()])) for m, rp in RP.items()}
    out["P_mean"] = {m: float(np.mean([v[1] for v in rp.values()])) for m, rp in RP.items()}
    own = {m: [c for c in cats if c not in skip.get(m.split("_")[0], ())] for m in F}
    out["F_category_mean"] = {m: float(np.mean([j11_analyse.cat_mean(f, c) for c in own[m]]))
                              for m, f in F.items()}
    out["F_per_category"] = {m: {c: (j11_analyse.cat_mean(f, c) if c in own[m] else None) for c in cats}
                             for m, f in F.items()}
    if skip:                     # amendment 2: the videos and categories every method has
        common = sorted(set.intersection(*(set(f) for f in F.values())))
        ccats = [c for c in cats if all(c in own[m] for m in F)]
        out["common"] = {"videos": len(common), "categories": ccats,
                         "F_mean": {m: float(np.mean([f[k] for k in common])) for m, f in F.items()},
                         "R_mean": {m: float(np.mean([RP[m][k][0] for k in common])) for m in F},
                         "P_mean": {m: float(np.mean([RP[m][k][1] for k in common])) for m in F},
                         "F_category_mean": {m: float(np.mean([j11_analyse.cat_mean(f, c) for c in ccats]))
                                             for m, f in F.items()}}
    out["static_recall"] = static
    with open(res / "static_series.csv", "w", newline="") as fh:     # per-frame recall in each static period
        w = csv.writer(fh)
        w.writerow(["method", "video", "object", "frame", "frames_since_start", "hit", "static_px"])
        for rel, d in by.items():
            if inv[rel] not in F:
                continue
            for n, r in d.items():
                for p in r["static"]:
                    for i, hit, cnt in p["series"]:
                        w.writerow([inv[rel], n, p["object"], i, i - p["start"], hit, cnt])
    keys = sorted(keyof.values())
    pairs = [("V2log", "OFFlog"), ("V2log", "V0"), ("DONLY", "V2log"), ("V5", "V2log"), ("DONLY", "OFFlog"),
             ("V0", "OFFlog")]
    pairs += [("V2log", f"{b}_{s}") for b in BASE for s in ("auth", "eq")]
    pairs += [("DONLY", f"{b}_{s}") for b in BASE for s in ("auth", "eq")]
    pairs += [("DONLY", e) for e in args.extra]
    out["paired_tests"] = {f"{a}_vs_{b}": j11_analyse.paired(F[a], F[b], [k for k in keys if k in F[a] and k in F[b]])
                           for a, b in pairs if a in F and b in F}

    if not args.no_events:
        tags = [meth[m] for m in F]
        with Pool(min(args.workers, len(videos))) as pool:
            ev = dict(pool.map(j11_events.events_of, [(v, str(root), tags) for v in videos]))
        erows = [r for v in sorted(ev) for r in ev[v]]
        if erows:
            with open(res / "events.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(erows[0].keys()))
                w.writeheader()
                w.writerows(erows)
            out["events"] = {"n": len(erows), "per_video": {v: len(ev[v]) for v in sorted(ev) if ev[v]},
                             "recall": {inv[t]: float(np.mean([r[t] / r["px"] for r in erows])) for t in tags},
                             "duration_s": [round(r["dur"] / j11_analyse.FPS, 2) for r in erows]}
        if (res / "e11").is_dir() and "OFFlog" in F:
            with Pool(min(args.workers, len(videos))) as pool:
                e11 = dict(pool.map(j11_analyse.e11_video, [(v, root / "runs", res) for v in videos]))
            e11 = {k: v for k, v in e11.items() if v is not None and sum(v["n"])}
            if e11:
                pooled = {k: np.sum([e11[v][k] for v in e11], axis=0).tolist() for k in ("n", "detected", "predicted")}
                bins = j11_analyse.AGE_BINS_S
                out["e11"] = {"per_video": e11, "pooled": pooled,
                              "bins_s": [b if math.isfinite(b) else None for b in bins],
                              "measured": [d / n if n else None for d, n in zip(pooled["detected"], pooled["n"])],
                              "predicted": [p / n if n else None for p, n in zip(pooled["predicted"], pooled["n"])],
                              "units": int(sum(e11[v]["units"] for v in e11)),
                              "early_loss": int(sum(e11[v]["early_loss"] for v in e11))}

    with open(res / "per_video.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "video", *F])
        for k in keys:
            w.writerow([*k, *(f"{F[m][k]:.4f}" if k in F[m] else "" for m in F)])
    (res / "analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("F_mean", "static_recall", "incomplete") if k in out}, indent=1))


if __name__ == "__main__":
    main()
