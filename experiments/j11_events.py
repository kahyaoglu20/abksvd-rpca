"""J11 §3.6: exact paired tests and event-level retention on CDnet IOM.

Stop events: per frame, 8-connected components of ground-truth motion pixels whose foreground
age is >= 3 s (ages counted from frame 1), linked across frames by overlap (a component inherits
the id of the previous-frame event it overlaps most, otherwise it starts a new event). Only frames
of the temporal ROI are scored. Event recall = detected share of the event's pixel-frames.
Uncertainty: cluster bootstrap over videos, then events within each drawn video (5000 draws).
A stop event's duration is the largest foreground age among its pixels in its last frame
(censored at the end of the video).

    python experiments/j11_events.py --dataset <cdnet>/dataset --runs <cdnet>/runs \
        --tags paper_off j4_V0 j4_V2 j11_DONLY j11_V5
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402

FPS = 30.0
OLD = int(3 * FPS)
EIGHT = np.ones((3, 3), bool)
RES = ROOT / "experiments" / "results"
DEV = ("baseline", "dynamicBackground", "cameraJitter", "shadow", "thermal")


def events_of(args):
    video, runs, tags = args
    age = None
    prev_lab, prev_ids = None, None
    next_id = 0
    ev: dict[int, dict] = {}
    for i in range(1, video.last + 1):
        g = cdnet._read_png(video.gt_file(i))
        g = g[..., 0] if g.ndim == 3 else g
        age = np.zeros(g.shape, np.int64) if age is None else age
        age = np.where(g == cdnet.MOTION, age + 1, 0)
        old = age >= OLD
        lab, n = ndimage.label(old, structure=EIGHT)
        ids = np.zeros(n + 1, np.int64)
        for k in range(1, n + 1):
            m = lab == k
            owner = 0
            if prev_lab is not None:
                over = prev_lab[m]
                over = over[over > 0]
                if over.size:
                    owner = prev_ids[np.bincount(over).argmax()]
            if owner == 0:
                next_id += 1
                owner = next_id
                ev[owner] = {"first": i, "last": i, "px": 0, "dur": 0, **{t: 0 for t in tags}}
            ids[k] = owner
            e = ev[owner]
            e["last"] = i
            e["dur"] = int(age[m].max())
            if i >= video.first:
                e["px"] += int(m.sum())
        if i >= video.first and n:
            for t in tags:
                b = cdnet.as_binary(cdnet._read_png(str(pathlib.Path(runs) / t / video.category / video.name /
                                                        f"bin{i:06d}.png"))) == 255
                hit = np.bincount(lab[b & old], minlength=n + 1)
                for k in range(1, n + 1):
                    ev[ids[k]][t] += int(hit[k])
        prev_lab, prev_ids = lab, ids
    rows = [{"video": video.name, "event": k, **e} for k, e in ev.items() if e["px"] > 0]
    return video.name, rows


def boot(rows, tags, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    by_vid: dict[str, list] = {}
    for r in rows:
        by_vid.setdefault(r["video"], []).append(r)
    vids = sorted(by_vid)
    rec = {v: {t: np.array([e[t] / e["px"] for e in by_vid[v]]) for t in tags} for v in vids}
    stats = {t: [] for t in tags}
    for _ in range(n):
        draw = rng.choice(len(vids), len(vids))
        idx = [(vids[j], rng.integers(0, len(by_vid[vids[j]]), len(by_vid[vids[j]]))) for j in draw]
        for t in tags:
            stats[t].append(float(np.mean(np.concatenate([rec[v][t][k] for v, k in idx]))))
    point = {t: float(np.mean(np.concatenate([rec[v][t] for v in vids]))) for t in tags}
    return point, {t: (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))) for t, s in stats.items()}, stats


def f_per_video(path: pathlib.Path, variant: str | None = None) -> dict[tuple[str, str], float]:
    out = {}
    for r in csv.DictReader(open(path)):
        if variant is not None and r["variant"] != variant:
            continue
        tp, fp, fn = (float(r[k]) for k in ("TP", "FP", "FN"))
        out[(r["category"], r["video"])] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return out


def exact_tests(runs: pathlib.Path) -> dict:
    j4 = RES / "j4_policy" / "raw.csv"
    v0, v2 = f_per_video(j4, "V0"), f_per_video(j4, "V2")
    off = f_per_video(runs / "paper_off" / "cm.csv")
    off.update(f_per_video(runs / "paper_off_dev" / "cm.csv"))
    out = {}
    for split, keep in (("IOM", lambda c: c == "intermittentObjectMotion"), ("development", lambda c: c in DEV)):
        keys = sorted(k for k in v2 if keep(k[0]))
        for name, ref in (("V2_vs_V0", v0), ("V2_vs_off", off)):
            a = np.array([v2[k] for k in keys])
            b = np.array([ref[k] for k in keys])
            two = wilcoxon(a, b, alternative="two-sided", method="exact")
            one = wilcoxon(a, b, alternative="greater", method="exact")
            out[f"{split}_{name}"] = {"n": len(keys), "mean_diff": float(np.mean(a - b)), "wins": int(np.sum(a > b)),
                                      "p_two_sided": float(two.pvalue), "p_one_sided": float(one.pvalue)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", default=str(RES / "j11_events"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = cdnet.list_videos(args.dataset, ["intermittentObjectMotion"])
    with Pool(len(videos)) as pool:
        res = dict(pool.map(events_of, [(v, args.runs, args.tags) for v in videos]))
    rows = [r for v in sorted(res) for r in res[v]]
    with open(out / "events.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    point, ci, draws = boot(rows, args.tags)
    diffs = {}
    for a in args.tags:
        for b in args.tags:
            if a < b:
                d = np.array(draws[a]) - np.array(draws[b])
                diffs[f"{a}-{b}"] = {"point": point[a] - point[b], "ci": [float(np.percentile(d, 2.5)),
                                                                         float(np.percentile(d, 97.5))]}
    dur = np.array([r["dur"] for r in rows]) / FPS
    summary = {"events": len(rows), "events_per_video": {v: len(res[v]) for v in sorted(res)},
               "event_recall": {t: {"mean": point[t], "ci95": ci[t]} for t in args.tags}, "differences": diffs,
               "stop_duration_s_quantiles": {q: float(np.percentile(dur, q)) for q in (10, 25, 50, 75, 90)},
               "exact_tests": exact_tests(pathlib.Path(args.runs))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
