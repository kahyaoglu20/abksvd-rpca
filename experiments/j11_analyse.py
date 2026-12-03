"""J11 analysis (release 2.0.0): reproduction, P10, V5, E12 (DONLY), E13 (T_p sweep) and E11.

Definitions are those of paper/steps/J11_v2_review_response.md §3; nothing is tuned here.

    python experiments/j11_analyse.py --dataset <cdnet>/dataset --runs <cdnet>/runs

Inputs: experiments/results/j11/{raw.csv, looks/, lockin/, e11/}, experiments/results/j4_policy/raw.csv,
<runs>/paper_off{,_dev}/cm.csv, and the OFFlog IOM masks (<runs>/j11_OFFlog) for E11.
Output: experiments/results/j11/analysis.json and e11_curves.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402

RES = ROOT / "experiments" / "results"
J11 = RES / "j11"
DEV = ("baseline", "dynamicBackground", "cameraJitter", "shadow", "thermal")
IOM = "intermittentObjectMotion"
FPS = 30.0
T_REL = 90                       # frames (configs/paper.toml: background.release_after)
KDET = 2.576                     # detection threshold at pfa 1e-2 (two-sided normal quantile)
AGE_BINS_S = (1.0, 3.0, 5.0, 10.0, 30.0, 60.0, math.inf)
TP_ORDER = ("TP1", "TP2", "TP5", "TP10", "TP15", "TP30", "TP60", "TPinf")
TP_SECONDS = {"TP1": 1, "TP2": 2, "TP5": 5, "TP10": 10, "TP15": 15, "TP30": 30, "TP60": 60, "TPinf": math.inf}


def fmeas(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def load_cm(path: pathlib.Path, variant: str | None = None, key: str = "variant") -> dict:
    out = {}
    for r in csv.DictReader(open(path)):
        if variant is not None and r.get(key) != variant:
            continue
        out[(r["category"], r["video"])] = [float(r[k]) for k in ("TP", "FP", "FN", "TN", "SE")]
    return out


def fs(cms: dict) -> dict:
    return {k: fmeas(v[0], v[1], v[2]) for k, v in cms.items()}


def cat_mean(f: dict, cat: str) -> float:
    vals = [v for (c, _), v in f.items() if c == cat]
    return float(np.mean(vals)) if vals else float("nan")


def dev_mean(f: dict) -> float:
    return float(np.mean([cat_mean(f, c) for c in DEV]))


def paired(a: dict, b: dict, keys: list) -> dict:
    x = np.array([a[k] for k in keys])
    y = np.array([b[k] for k in keys])
    d = x - y
    nz = d != 0
    out = {"n": len(keys), "mean_diff": float(d.mean()), "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
           "ties": int((~nz).sum())}
    if nz.sum() >= 1:
        out["p_two_sided"] = float(wilcoxon(x[nz], y[nz], alternative="two-sided", method="exact").pvalue)
        out["p_greater"] = float(wilcoxon(x[nz], y[nz], alternative="greater", method="exact").pvalue)
        out["p_less"] = float(wilcoxon(x[nz], y[nz], alternative="less", method="exact").pvalue)
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> list:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def policy_comparison(runs: pathlib.Path) -> dict:
    raw = J11 / "raw.csv"
    rows = list(csv.DictReader(open(raw)))
    variants = sorted({r["variant"] for r in rows})
    new = {v: fs(load_cm(raw, v)) for v in variants}
    j4 = {v: fs(load_cm(RES / "j4_policy" / "raw.csv", v)) for v in ("V0", "V1", "V2", "V3", "V4")}
    off = fs(load_cm(runs / "paper_off" / "cm.csv"))
    off.update(fs(load_cm(runs / "paper_off_dev" / "cm.csv")))
    allf = {**{f"j4_{k}": v for k, v in j4.items()}, "Off": off, **new}
    keys_dev = sorted(k for k in j4["V2"] if k[0] in DEV)
    keys_iom = sorted(k for k in j4["V2"] if k[0] == IOM)
    out = {"summary": {}, "tests": {}, "per_video_iom": {}}
    for name, f in allf.items():
        have_dev = all(k in f for k in keys_dev)
        out["summary"][name] = {"iom": cat_mean(f, IOM), "dev": dev_mean(f) if have_dev else None,
                                "dev_cats": {c: cat_mean(f, c) for c in DEV} if have_dev else None}
        out["per_video_iom"][name] = {k[1]: f[k] for k in keys_iom if k in f}
    for name in new:
        f = new[name]
        for ref in ("j4_V0", "j4_V2", "Off"):
            for split, keys in (("dev", keys_dev), ("iom", keys_iom)):
                if all(k in f for k in keys):
                    out["tests"][f"{name}_vs_{ref}_{split}"] = paired(f, allf[ref], keys)
    for a, b in (("j4_V2", "j4_V0"), ("j4_V2", "Off"), ("j4_V0", "Off"), ("j4_V2", "j4_V4")):
        for split, keys in (("dev", keys_dev), ("iom", keys_iom)):
            out["tests"][f"{a}_vs_{b}_{split}"] = paired(allf[a], allf[b], keys)
    # reproduction of the frozen method and of the archived runs
    j4cm = load_cm(RES / "j4_policy" / "raw.csv", "V2")
    v2log = load_cm(raw, "V2log")
    j4v4 = load_cm(RES / "j4_policy" / "raw.csv", "V4")
    tpinf = load_cm(raw, "TPinf")
    rep = {"V2log_cm_equal_j4_V2": int(sum(v2log[k][:4] == j4cm[k][:4] for k in v2log if k in j4cm)),
           "V2log_videos": len(v2log),
           "TPinf_cm_equal_j4_V4": int(sum(tpinf[k][:4] == j4v4[k][:4] for k in tpinf if k in j4v4)),
           "TPinf_videos": len(tpinf)}
    for r in rows:
        if r["variant"] in ("V2log", "OFFlog", "TPinf") and r["category"] == IOM:
            rep.setdefault(f"{r['variant']}_iom_masks_same", 0)
            rep.setdefault(f"{r['variant']}_iom_masks_diff", 0)
            rep[f"{r['variant']}_iom_masks_same"] += int(r["masks_same"])
            rep[f"{r['variant']}_iom_masks_diff"] += int(r["masks_diff"])
    out["reproduction"] = rep
    out["timing_ms"] = {v: float(np.mean([float(r["ms_mean"]) for r in rows if r["variant"] == v])) for v in variants}
    out["tp_sweep"] = {t: {"seconds": TP_SECONDS[t], "iom": out["summary"][t]["iom"], "dev": out["summary"][t]["dev"]}
                       for t in TP_ORDER if t in out["summary"]}
    return out


def verifier_rates() -> dict:
    out = {}
    for variant in ("V2log", "V5"):
        files = sorted((J11 / "looks").glob(f"{variant}_*.csv"))
        if not files:
            continue
        rows = [r for p in files for r in csv.DictReader(open(p))]
        roi = [r for r in rows if r["kind"] == "roi"]
        fused = [r for r in rows if r["kind"] == "fused"]
        res = {"looks_roi": len(roi), "looks_fused": len(fused), "per_video": {}}

        def rates(sel):
            o = [r for r in sel if r["cls"] == "O"]
            e = [r for r in sel if r["cls"] == "E"]
            miss = sum(1 for r in o if r["found"] == "0")
            conf = sum(1 for r in e if r["found"] == "1")
            return {"n_O": len(o), "alpha": miss / len(o) if o else None, "alpha_ci": wilson(miss, len(o)),
                    "n_E": len(e), "beta": conf / len(e) if e else None, "beta_ci": wilson(conf, len(e)),
                    "n_other": sum(1 for r in sel if r["cls"] == "other")}

        res["pooled"] = rates(roi)
        for v in sorted({r["video"] for r in roi}):
            res["per_video"][v] = rates([r for r in roi if r["video"] == v])
        res["fused_by_class"] = {c: sum(1 for r in fused if r["cls"] == c) for c in ("O", "E", "other")}
        # lag-1 agreement of successive ROI verdicts on the same track, within a class
        lag = {}
        for c in ("O", "E"):
            p = np.mean([r["found"] == "1" for r in roi if r["cls"] == c]) if any(r["cls"] == c for r in roi) else np.nan
            agree = pairs = 0
            by_track: dict = {}
            for r in roi:
                by_track.setdefault((r["video"], r["track"]), []).append(r)
            for seq in by_track.values():
                seq.sort(key=lambda r: int(r["frame"]))
                for a, b in zip(seq, seq[1:]):
                    if a["cls"] == c and b["cls"] == c:
                        pairs += 1
                        agree += a["found"] == b["found"]
            lag[c] = {"pairs": pairs, "agreement": agree / pairs if pairs else None,
                      "expected_independent": float(p * p + (1 - p) * (1 - p)) if np.isfinite(p) else None,
                      "found_rate": float(p) if np.isfinite(p) else None}
        res["lag1"] = lag
        out[variant] = res
    lock = {}
    for p in sorted((J11 / "lockin").glob("*.json")):
        variant, video = p.stem.split("_", 1)
        d = json.loads(p.read_text())
        tot = d["fp_total"] or 1
        old = d["old_fg"] or 1
        lock.setdefault(variant, {})[video] = {
            **d, "share_fp_verified": d["fp_verified"] / tot, "share_fp_unverified": d["fp_unverified"] / tot,
            "share_fp_protected": (d["fp_verified"] + d["fp_unverified"]) / tot,
            "coverage_old": (d["old_cov_verified"] + d["old_cov_unverified"]) / old}
    out["lockin"] = lock
    return out


def e11_video(args):
    video, runs, *rest = args
    logs = pathlib.Path(rest[0]) if rest else J11          # J12 passes the clean datasets' log folder
    npz = logs / "e11" / f"{video.name}.npz"
    if not npz.exists():
        return video.name, None
    z = np.load(npz)
    lev = z["lev"]
    hbar = float(np.nanmean(lev))
    rate = -math.log(1.0 - hbar)
    by_start: dict[int, tuple] = {}
    for s in np.unique(z["start"]):
        sel = z["start"] == s
        by_start[int(s)] = (z["pix"][sel], z["contrast"][sel])
    mdir = runs / "j11_OFFlog" / video.category / video.name
    age = None
    gam = None                     # contrast of the current run of each pixel (nan: unknown)
    miss_run = None
    early = None                   # run lost for 5 consecutive frames at ages 31..90
    nb = len(AGE_BINS_S) - 1
    n_bin = np.zeros(nb, np.int64)
    det_bin = np.zeros(nb, np.int64)
    pred_bin = np.zeros(nb, np.int64)
    finished = {"units": 0, "early_loss": 0, "below_kdet": 0}
    ap_all = []
    for i in range(1, video.last + 1):
        g = cdnet._read_png(video.gt_file(i))
        g = g[..., 0] if g.ndim == 3 else g
        if age is None:
            age = np.zeros(g.shape, np.int64)
            gam = np.full(g.shape, np.nan, np.float32)
            miss_run = np.zeros(g.shape, np.int32)
            early = np.zeros(g.shape, bool)
        mot = g == cdnet.MOTION
        ended = (age > 0) & ~mot
        if ended.any():
            unit = ended & (age >= 90) & np.isfinite(gam) & (gam > KDET)
            finished["units"] += int(unit.sum())
            finished["early_loss"] += int((unit & early).sum())
            finished["below_kdet"] += int((ended & (age >= 90) & np.isfinite(gam) & (gam <= KDET)).sum())
            gam[ended] = np.nan
            miss_run[ended] = 0
            early[ended] = False
        age = np.where(mot, age + 1, 0)
        if i - 29 in by_start:
            pix, c = by_start[i - 29]
            gam.flat[pix] = c
        if i < video.first:
            continue
        b = cdnet.as_binary(cdnet._read_png(str(mdir / f"bin{i:06d}.png"))) == 255
        valid = mot & (age >= 31) & np.isfinite(gam) & (gam > KDET)
        miss_run = np.where(valid & ~b, miss_run + 1, 0)
        early |= valid & (age <= T_REL) & (miss_run >= 5)
        if not valid.any():
            continue
        a_s = age[valid] / FPS
        ap = T_REL + np.log(gam[valid] / KDET) / rate
        k = np.searchsorted(AGE_BINS_S, a_s, side="right") - 1
        ok = (k >= 0) & (k < nb)
        np.add.at(n_bin, k[ok], 1)
        np.add.at(det_bin, k[ok], b[valid][ok].astype(np.int64))
        np.add.at(pred_bin, k[ok], (ap[ok] > age[valid][ok]).astype(np.int64))
        new_units = valid & (age == 31)
        if new_units.any():
            ap_all.append(T_REL + np.log(gam[new_units] / KDET) / rate)
    unit = (age >= 90) & np.isfinite(gam) & (gam > KDET)          # runs still open at the end (censored)
    finished["units"] += int(unit.sum())
    finished["early_loss"] += int((unit & early).sum())
    ap_all = np.concatenate(ap_all) if ap_all else np.zeros(0)
    return video.name, {"hbar": hbar, "rank_mean": float(np.mean(z["rank"][z["rank"] > 0])) if (z["rank"] > 0).any() else 0.0,
                        "n": n_bin.tolist(), "detected": det_bin.tolist(), "predicted": pred_bin.tolist(),
                        "ap_median_s": float(np.median(ap_all) / FPS) if ap_all.size else None,
                        "ap_q90_s": float(np.percentile(ap_all, 90) / FPS) if ap_all.size else None, **finished}


def e11(dataset: str, runs: pathlib.Path) -> dict:
    videos = cdnet.list_videos(dataset, [IOM])
    with Pool(len(videos)) as pool:
        res = dict(pool.map(e11_video, [(v, runs) for v in videos]))
    res = {k: v for k, v in res.items() if v is not None}
    if not res:
        return {}
    nb = len(AGE_BINS_S) - 1
    pooled = {k: np.sum([res[v][k] for v in res], axis=0).tolist() for k in ("n", "detected", "predicted")}
    rows = []
    for v in [*sorted(res), "pooled"]:
        d = pooled if v == "pooled" else res[v]
        for j in range(nb):
            n = d["n"][j]
            rows.append({"video": v, "age_lo_s": AGE_BINS_S[j], "age_hi_s": AGE_BINS_S[j + 1], "n": n,
                         "measured_recall": d["detected"][j] / n if n else "",
                         "predicted_survival": d["predicted"][j] / n if n else ""})
    with open(J11 / "e11_curves.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    units = sum(res[v]["units"] for v in res)
    return {"per_video": res, "pooled": pooled, "bins_s": [b if math.isfinite(b) else None for b in AGE_BINS_S],
            "units": units, "early_loss_share": sum(res[v]["early_loss"] for v in res) / units if units else None,
            "below_kdet": sum(res[v]["below_kdet"] for v in res)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--skip-e11", action="store_true")
    args = ap.parse_args()
    runs = pathlib.Path(args.runs)
    out = {"policies": policy_comparison(runs), "verifier": verifier_rates()}
    if not args.skip_e11:
        out["e11"] = e11(args.dataset, runs)
    (J11 / "analysis.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"summary": out["policies"]["summary"], "reproduction": out["policies"]["reproduction"]},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
