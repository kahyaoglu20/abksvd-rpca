"""Generate every number, table and figure of the manuscripts from raw results.

Nothing in paper/short or paper/extended is typed by hand: numbers come from
paper/generated/numbers.tex (LaTeX macros), tables from paper/generated/*.tex,
figures from paper/figures/*.pdf — all written here from the raw files listed
in experiments/REGISTRY.md. External numbers (official CDnet results of other
methods) are quoted from changedetection.net with the access date.

    python paper/scripts/make_artifacts.py --cdnet data/cdnet2014
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import sys

import numpy as np

PKG = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle as style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

style.setup()

RES = PKG / "experiments" / "results"
GEN = PKG / "paper" / "generated"
FIG = PKG / "paper" / "figures"
DEV = ("baseline", "dynamicBackground", "cameraJitter", "shadow", "thermal")
HELD = ("badWeather", "lowFramerate", "nightVideos", "PTZ", "turbulence")
IOM = "intermittentObjectMotion"
BASELINES = (("GRASTA", "grasta"), ("NORST", "norst"), ("OR-PCA", "orpca"), ("incPCP", "incpcp"))
IOM_VIDEOS = ("abandonedBox", "parking", "sofa", "streetLight", "tramstop", "winterDriveway")
CAT_SHORT = {"baseline": "Baseline", "dynamicBackground": "Dyn.\\ bg.", "cameraJitter": "Jitter",
             "shadow": "Shadow", "thermal": "Thermal", IOM: "IOM", "badWeather": "Bad weather",
             "lowFramerate": "Low fr.", "nightVideos": "Night", "PTZ": "PTZ", "turbulence": "Turbul."}
# Official changedetection.net results (category IOM, F-measure), accessed 2026-10-23
# (experiments: lit/LITERATURE_REPORT.md §4a; per-video values recomputed from the method pages).
OFFICIAL_IOM = {"GMM (Stauffer--Grimson)": 0.5207, "GMM (Zivkovic)": 0.5325, "pROST": 0.4127,
                "SuBSENSE": 0.6569, "WisenetMD": 0.7264, "PAWCS": 0.7764, "FTSG": 0.7891,
                "SemanticBGS$^\\S$": 0.7878, "BSUV-Net 2.0$^\\S$": 0.8263, "RT-SBS-v2$^\\S$": 0.8946}
# $^\S$: uses a pretrained deep network (semantic segmentation or a network trained on other
# videos) without being labelled supervised on the site; supervised methods are not listed.
OFFICIAL_KEYS = {"GMM (Stauffer--Grimson)": "OffGmmSG", "GMM (Zivkovic)": "OffGmmZ", "pROST": "OffProst",
                 "SuBSENSE": "OffSubsense", "WisenetMD": "OffWisenet", "PAWCS": "OffPawcs", "FTSG": "OffFtsg",
                 "SemanticBGS$^\\S$": "OffSemantic", "BSUV-Net 2.0$^\\S$": "OffBsuv",
                 "RT-SBS-v2$^\\S$": "OffRtsbs"}

macros: dict[str, str] = {}


def mac(name: str, value: str) -> None:
    assert re.fullmatch(r"[A-Za-z]+", name), name
    macros[name] = value


def read_any(path: pathlib.Path) -> str:
    """Text written by earlier scripts: UTF-8, or the Windows code page they defaulted to."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf8")
    except UnicodeDecodeError:
        return raw.decode("cp1254")


def f3(x: float) -> str:
    return f"{x:.3f}"


def cms_from_csv(path: pathlib.Path, variant: str | None = None) -> dict[tuple[str, str], np.ndarray]:
    out = {}
    for r in csv.DictReader(open(path)):
        if variant is not None and r.get("variant", r.get("config")) != variant:
            continue
        out[(r["category"], r["video"])] = np.array([int(r[k]) for k in ("TP", "FP", "FN", "TN", "SE")])
    return out


def F(cms: dict) -> dict[tuple[str, str], float]:
    return {k: cdnet.metrics(v)["fmeasure"] for k, v in cms.items()}


def cat_mean(fs: dict, cat: str) -> float:
    vals = [f for (c, _), f in fs.items() if c == cat]
    return float(np.mean(vals)) if vals else float("nan")


# --------------------------------------------------------------------------- synthetic


def absorption_law() -> None:
    rows = list(csv.DictReader(open(RES / "e01" / "raw.csv")))
    for r in rows:
        for k, v in r.items():
            if k != "op":
                r[k] = float(v)
    head = [r for r in rows if r["contrast"] >= 10]
    absorbed = [r for r in head if r["measured"] >= 0]
    never = [r for r in absorbed if r["pred_prop1"] < 0]
    err = np.array([abs(r["pred"] - r["measured"]) for r in absorbed])
    rel = np.array([abs((r["pred"] - r["release"]) - (r["measured"] - r["release"])) / max(r["measured"] - r["release"], 1)
                    for r in absorbed])
    rng = np.random.default_rng(0)
    boot = np.median(rel[rng.integers(0, rel.size, (2000, rel.size))], axis=1)
    cross = np.array([r["pred_rank"] - r["measured_cross"] for r in head if r["measured_cross"] >= 0 and r["pred_rank"] >= 0])
    lev = [r for r in absorbed if not (0 <= r["measured_cross"] <= r["measured"] + 1)]
    lev_ratio = {op: np.median([(r["pred_lev"] - r["release"]) / max(r["measured"] - r["release"], 1)
                                for r in lev if r["op"] == op]) for op in ("soft", "release")}
    p1 = [r for r in absorbed if r["pred_prop1"] >= 0]
    rel_p1 = np.array([abs((r["pred_prop1"] - r["release"]) - (r["measured"] - r["release"])) / max(r["measured"] - r["release"], 1)
                       for r in p1])
    mac("EoneRuns", f"{len(rows):,}".replace(",", "{,}"))
    mac("EoneHead", f"{len(head):,}".replace(",", "{,}"))
    mac("EoneNever", f"{len(never):,}".replace(",", "{,}"))
    mac("EoneMedAbs", f"{np.median(err):.0f}")
    mac("EoneWithinThree", f"{100 * np.mean(err <= 3):.0f}")
    mac("EoneWithinTen", f"{100 * np.mean(err <= 10):.0f}")
    mac("EoneRel", f"{np.median(rel):.3f}")
    mac("EoneRelLo", f"{np.percentile(boot, 2.5):.3f}")
    mac("EoneRelHi", f"{np.percentile(boot, 97.5):.3f}")
    mac("EoneRelPropOne", f"{np.median(rel_p1):.3f}")
    mac("EoneCrossMed", f"{np.median(cross):+.0f}".replace("+0", "0"))
    mac("EoneCrossLo", f"{np.percentile(cross, 25):+.0f}".replace("+0", "0"))
    mac("EoneCrossHi", f"{np.percentile(cross, 75):+.0f}".replace("+0", "0"))
    mac("EoneCrossN", f"{cross.size:,}".replace(",", "{,}"))
    mac("EoneLevSoft", f"{lev_ratio['soft']:.3f}")
    mac("EoneLevRelease", f"{lev_ratio['release']:.3f}")
    mac("EoneLevN", f"{len(lev):,}".replace(",", "{,}"))
    mac("EoneCrossCount", f"{len(absorbed) - len(lev):,}".replace(",", "{,}"))
    by_op = {}
    for op in ("soft", "release"):
        sel = [x for x, r in zip(rel, absorbed) if r["op"] == op]
        by_op[op] = np.median(sel)
    mac("EoneRelSoft", f"{by_op['soft']:.3f}")
    mac("EoneRelRelease", f"{by_op['release']:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 1.5), sharey=True)
    for ax, key, title in ((axes[0], "pred", "Two-mechanism law"), (axes[1], "pred_prop1", "Accumulated-leak rule")):
        for op, color, marker, lab in (("soft", style.BLUE, "o", "soft cleaning"),
                                       ("release", style.ORANGE, "s", "impute + release")):
            sel = [r for r in absorbed if r["op"] == op]
            m = np.array([r["measured"] - r["release"] + 1 for r in sel])
            p = np.array([(r[key] - r["release"] + 1) if r[key] >= 0 else np.nan for r in sel])
            ok = np.isfinite(p)
            ax.scatter(p[ok], m[ok], s=2.5, alpha=0.35, color=color, marker=marker, linewidths=0, label=lab)
            if (~ok).any():
                ax.scatter(np.full((~ok).sum(), 2500.0), m[~ok], s=3, alpha=0.35, color=color, marker="x",
                           linewidths=0.4)
        ax.plot([1, 3000], [1, 3000], color=style.INK, lw=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.8, 4000)
        ax.set_ylim(0.8, 1500)
        ax.set_title(title, pad=3)
        ax.set_xlabel("predicted (frames)")
    axes[0].set_ylabel("measured (frames)")
    leg = axes[0].legend(loc="lower right", handletextpad=0.2, markerscale=3, borderaxespad=0.1)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    axes[1].text(2400, 1.15, r"$\times$: declared never absorbed", ha="right", fontsize=6.2, color=style.MUTED)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    style.save(fig, FIG / "fig_absorption.pdf")


def pct(x: float) -> str:
    return f"{100 * x:.0f}"


def e1s() -> None:
    """E1-S (J11 §3.1): predictors of Theorem 1 re-scored offline (experiments/e01s_rescore.py)."""
    a = json.loads((RES / "e01s" / "analysis.json").read_text())
    assert a["reproduction_mismatches"] == 0
    P, S = a["predictors"], a["strata"]
    mac("EoneWithinTwoPct", pct(P["pred"]["within_x2"]))
    mac("EoneOffTwoPct", pct(1 - P["pred"]["within_x2"]))
    mac("EonePninety", f"{P['pred']['p90_rel']:.2f}")
    for op, name in (("soft", "Soft"), ("release", "Release")):
        mac(f"Eone{name}Pninety", f"{S[f'pred op={op}']['p90_rel']:.2f}")
        mac(f"Eone{name}WithinTwoPct", pct(S[f"pred op={op}"]["within_x2"]))
    for key, name in (("pred_secular", "Sec"), ("pred_capture", "Cap"), ("pred_prior_r", "PriorR"),
                      ("pred_prior_h", "PriorH")):
        mac(f"Eone{name}WithinTwoPct", pct(P[key]["within_x2"]))
        mac(f"Eone{name}Pninety", f"{P[key]['p90_rel']:.2f}")
        mac(f"Eone{name}Rel", f"{P[key]['med_rel']:.3f}")
    c = a["cross_rank_secular"]
    mac("EoneSecCrossMed", f"{c['median']:+.0f}".replace("+0", "0"))
    mac("EoneSecCrossLo", f"{c['q25']:+.0f}".replace("+0", "0"))
    mac("EoneSecCrossHi", f"{c['q75']:+.0f}".replace("+0", "0"))
    mac("EoneSecCrossFalse", str(c["predicted_never_observed"]))
    mac("EoneSecCrossMissed", str(c["observed_never_predicted"]))
    c = a["cross_pred_rank"]
    mac("EoneCrossFalse", str(c["predicted_never_observed"]))
    mac("EoneCrossMissed", str(c["observed_never_predicted"]))
    mac("EoneBracketPct", pct(a["bracket"]["coverage"]))
    mac("EoneSpearman", f"{a['corollary_i']['spearman']:.2f}")
    mac("EoneSpearmanN", str(a["corollary_i"]["n"]))
    cl = a["release_cluster"]
    mac("EoneClusterN", str(cl["pred"]["n"]))
    mac("EoneClusterWithinTwoPct", pct(cl["pred"]["within_x2"]))
    mac("EoneClusterCapWithinTwoPct", pct(cl["pred_capture"]["within_x2"]))

    def row(name, d):
        n_txt = f"{d['n']:,}".replace(",", "{,}")
        return (f"{name} & {n_txt} & {d['med_abs']:.0f} & {pct(d['within3'])}\\,\\% & {pct(d['within_x2'])}\\,\\% & "
                f"{d['med_rel']:.3f} [{d['med_rel_lo']:.3f}, {d['med_rel_hi']:.3f}] & {d['p90_rel']:.2f} \\\\")
    out = ["\\begin{tabular}{@{}lrrrrlr@{}}", "\\toprule",
           "Predictor or subset & Runs & Med.\\ $|e|$ & ${\\le}3$ fr. & ${\\le}\\times2$ & Med.\\ rel.\\ err.\\ [95\\,\\% CI]"
           " & p90 \\\\", "\\midrule",
           "\\multicolumn{7}{@{}l}{\\emph{Predictors (all runs)}} \\\\"]
    for key, name in (("pred", "Pathwise, Weyl-bound crossing"), ("pred_secular", "Pathwise, secular crossing"),
                      ("pred_capture", "Secular + partial capture"), ("pred_prior_r", "A priori, $\\bar h=r_0(1-f)$"),
                      ("pred_prior_h", "A priori, pre-onset $\\bar h$")):
        out.append(row(name, P[key]))
    out += ["\\midrule", "\\multicolumn{7}{@{}l}{\\emph{Pathwise, Weyl-bound crossing, by subset}} \\\\"]
    out.append(row("Soft cleaning", S["pred op=soft"]))
    out.append(row("Impute + release", S["pred op=release"]))
    for f in ("0.9", "0.95", "0.97", "0.99"):
        out.append(row(f"$f={float(f):g}$", S[f"pred f={f}"]))
    for q in (1, 2, 3):
        out.append(row(f"Onset rank $r_0={q}$", S[f"pred r0={q}"]))
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_e1.tex").write_text("\n".join(out) + "\n", encoding="utf8")
    out = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
           "Predictor & Med.\\ $|e|$ & ${\\le}\\times2$ & Med.\\ rel. & p90 \\\\", "\\midrule"]
    for key, name in (("pred", "Pathwise, Weyl crossing"), ("pred_secular", "Pathwise, secular"),
                      ("pred_capture", "Secular + capture"), ("pred_prior_r", "A priori, $r_0(1-f)$"),
                      ("pred_prior_h", "A priori, pre-onset $\\bar h$")):
        d = P[key]
        out.append(f"{name} & {d['med_abs']:.0f} & {pct(d['within_x2'])}\\,\\% & {d['med_rel']:.3f} & "
                   f"{d['p90_rel']:.2f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_e1_short.tex").write_text("\n".join(out) + "\n", encoding="utf8")


def e10() -> None:
    """E10 (J11 §3.2): absorption time vs onset time for OR-PCA and GRASTA (authors' code)."""
    rows = list(csv.DictReader(open(RES / "e10" / "raw.csv")))
    data: dict = {}
    for r in rows:
        data.setdefault(r["method"], {}).setdefault(int(r["t0"]), {})[int(r["seed"])] = r
    t0s = sorted(data["orpca"])
    seeds = sorted(data["orpca"][t0s[0]])
    assert all(int(data[m][t][s]["measured"]) > 0 for m in data for t in t0s for s in seeds)

    def ratio(m, a, b):
        return float(np.median([int(data[m][b][s]["measured"]) / int(data[m][a][s]["measured"]) for s in seeds]))
    mac("EtenOrpcaRatioA", f"{ratio('orpca', 200, 400):.2f}")
    mac("EtenOrpcaRatioB", f"{ratio('orpca', 400, 800):.2f}")
    mac("EtenGrastaRatioA", f"{ratio('grasta', 200, 400):.2f}")
    mac("EtenGrastaRatioB", f"{ratio('grasta', 400, 800):.2f}")
    x = np.array([t for t in t0s for _ in seeds], float)
    y = np.array([int(data["orpca"][t][s]["measured"]) for t in t0s for s in seeds], float)
    slope, icpt = np.polyfit(x, y, 1)
    mac("EtenOrpcaSlope", f"{slope:.3f}")
    mac("EtenOrpcaIntercept", f"{icpt:.0f}")
    apr = np.array([float(data["orpca"][t][s]["pred_apriori"]) for t in t0s for s in seeds])
    path = np.array([float(data["orpca"][t][s]["pred_path"]) for t in t0s for s in seeds])
    mac("EtenAprioriFactor", f"{np.median(apr / y):.1f}")
    mac("EtenPathFactor", f"{np.median(path / y):.2f}")
    g = np.array([int(data["grasta"][t][s]["measured"]) for t in t0s for s in seeds], float)
    mac("EtenGrastaMed", f"{np.median(g):.0f}")
    mac("EtenSeeds", str(len(seeds)))
    mac("EtenOrpcaMedLo", f"{np.median(y[x == t0s[0]]):.0f}")
    mac("EtenOrpcaMedHi", f"{np.median(y[x == t0s[-1]]):.0f}")

    text = {"en": {"meas": "measured", "path": "pathwise gain", "apr": "a priori", "x": "onset time $t_0$ (frames)",
                   "y": "absorption time (frames)", "out": "fig_family.pdf"}}
    jit = {s: (i - (len(seeds) - 1) / 2) * 9 for i, s in enumerate(seeds)}
    for t in text.values():
        fig, ax = plt.subplots(figsize=(style.COLUMN, 1.55))
        for s in seeds:
            ax.scatter([t0 + jit[s] for t0 in t0s], [int(data["orpca"][t0][s]["measured"]) for t0 in t0s], s=9,
                       color=style.BLUE, edgecolors="white", linewidths=0.4, zorder=3,
                       label=f"OR-PCA, {t['meas']}" if s == seeds[0] else None)
            ax.scatter([t0 + jit[s] for t0 in t0s], [float(data["orpca"][t0][s]["pred_path"]) for t0 in t0s], s=9,
                       facecolors="none", edgecolors=style.BLUE, linewidths=0.6, zorder=3,
                       label=f"OR-PCA, {t['path']}" if s == seeds[0] else None)
            ax.scatter([t0 + jit[s] for t0 in t0s], [int(data["grasta"][t0][s]["measured"]) for t0 in t0s], s=9,
                       color=style.ORANGE, edgecolors="white", linewidths=0.4, zorder=3, marker="s",
                       label=f"GRASTA, {t['meas']}" if s == seeds[0] else None)
        tt = np.linspace(150, 850, 50)
        ax.plot(tt, tt * float(data["orpca"][t0s[0]][seeds[0]]["pred_apriori"]) / t0s[0], "--", color=style.BLUE,
                lw=0.8, label=f"OR-PCA, {t['apr']} ($\\propto t_0$)")
        ax.set_xticks(t0s)
        ax.set_xlabel(t["x"])
        ax.set_ylabel(t["y"])
        ax.set_ylim(0, 360)
        ax.legend(loc="upper left", fontsize=5.8, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
        fig.tight_layout(pad=0.3)
        style.save(fig, FIG / t["out"])


def idealised() -> None:
    rows = list(csv.DictReader(open(RES / "p02" / "summary.csv")))
    pairs = {}
    for r in rows:
        key = (r["f"], r["seed"], r["area"], r["contrast"], r["op"], r["release"])
        pairs.setdefault(key, {})[r["estimator"]] = int(float(r["measured"]))
    d = np.array([v["implemented"] - v["ideal"] for v in pairs.values() if len(v) == 2])
    mac("PtwoPairs", str(d.size))
    mac("PtwoMeanAbs", f"{np.mean(np.abs(d)):.1f}")
    mac("PtwoMax", str(int(np.max(np.abs(d)))))


def masked_precheck() -> None:
    lines = read_any(RES / "p06" / "precheck.txt").splitlines()[1:]
    out = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
           "Mask & $\\rho_{\\max}$ & Predicted & Measured (MC) & Bound/meas. \\\\", "\\midrule"]
    for ln in lines:
        parts = [p.strip() for p in ln.split("|")]
        mask = parts[0].split("@")[0].replace("x", "$\\times$")
        leak = re.search(r"leak ([0-9.]+)", parts[0]).group(1)
        meas = parts[3].replace("±", "$\\pm$").split("$\\pm$")
        name = f"{mask}" + ("" if float(leak) == 0 else f", leak {float(leak):.0%}".replace("%", "\\%"))
        out.append(f"{name} & {float(parts[1]):.2f} & {float(parts[2]):.2f} & {float(meas[0]):.2f} $\\pm$ {float(meas[1]):.2f} & {float(parts[6]):.2f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_masked_precheck.tex").write_text("\n".join(out) + "\n", encoding="utf8")
    rows = [[p.strip() for p in ln.split("|")] for ln in lines]
    leak = {r[0].split(" leak ")[0]: [] for r in rows}
    for r in rows:
        leak[r[0].split(" leak ")[0]].append((float(r[0].split(" leak ")[1]), float(re.split(r"\s", r[3])[0])))
    loose = [float(r[6]) for r in rows if float(r[0].split(" leak ")[1]) == 0]
    mac("PsixLooseLo", f"{min(loose):.2f}")
    mac("PsixLooseHi", f"{max(loose):.2f}")
    base = next(v for v in leak.values() if len(v) > 1)
    clean = dict(base)[0.0]
    rim = min(x for x in base if x[0] > 0)
    mac("PsixLeakPct", f"{rim[0] * 100:.0f}")
    mac("PsixLeakFactor", f"{rim[1] / clean:.0f}")
    mac("PsixTrials", f"{4000 * len(rows):,}".replace(",", "{,}"))


def loop_precheck() -> None:
    text = read_any(RES / "p07" / "precheck.txt").splitlines()
    pts = []
    for ln in text:
        m = re.match(r"\s+([0-9.]+)\s+([0-9.]+)\s+pred\s+([0-9.]+)\s+meas\s+([0-9.]+)", ln)
        if m:
            pts.append(tuple(float(x) for x in m.groups()))
    q = [ln for ln in text if "T*=" in ln]
    agree = sum(1 for ln in q if abs(float(re.search(r"T\*=\s*([0-9.]+)", ln).group(1)) -
                                    float(re.search(r"argmin=\s*([0-9.]+)", ln).group(1))) <= 0.5)
    mac("PsevenQuantAgree", str(agree))
    mac("PsevenQuantCases", str(len(q)))
    lam = [p for p in pts if p[1] == 15.0 and abs(p[0] - 0.2) < 1e-9][0]
    mac("PsevenLamTwoPred", f"{lam[2]:.1f}")
    mac("PsevenLamTwoMeas", f"{lam[3]:.1f}")

    fig, ax = plt.subplots(figsize=(style.COLUMN, 1.4))
    T = np.linspace(0.5, 40, 200)
    for lam_, ls in ((0.05, "-"), (0.1, "--"), (0.2, ":")):
        ax.plot(T, (np.exp(lam_ * T) - 1) / lam_, ls, color=style.BLUE)
        ax.text(41, (np.exp(lam_ * 40) - 1) / lam_, rf"$\lambda={lam_:g}$/s", va="center", fontsize=6.2,
                color=style.INK)
    ax.plot(T, T, "-", color=style.ORANGE)
    ax.text(41, 40, "non-\nresettable", va="center", fontsize=6.2, color=style.INK, linespacing=0.9)
    ax.text(2, 2.0e3, "resettable clocks", fontsize=6.2, color=style.BLUE, style="italic")
    ax.scatter([p[1] for p in pts], [p[3] for p in pts], s=14, color=style.INK, edgecolors="white", linewidths=0.6,
               zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0, 50)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel(r"protection horizon $T_p$ (s)")
    ax.set_ylabel("expected protection (s)")
    fig.tight_layout(pad=0.3)
    style.save(fig, FIG / "fig_persistence.pdf")


# ----------------------------------------------------------------------------- real data


def real_data(cdnet_root: pathlib.Path) -> None:
    runs = cdnet_root / "runs"
    base = cdnet_root / "baselines"
    j4 = {v: F(cms_from_csv(RES / "j4_policy" / "raw.csv", v)) for v in ("V0", "V4", "V1", "V2", "V3")}
    off = F(cms_from_csv(runs / "paper_off" / "cm.csv"))
    oracle = F(cms_from_csv(runs / "paper_oracle" / "cm.csv"))
    bl = {label: F(cms_from_csv(base / f"{key}_native" / "cm.csv")) for label, key in BASELINES
          if (base / f"{key}_native" / "cm.csv").exists()}
    grasta, norst = bl["GRASTA"], bl["NORST"]

    # leave-one-video-out (same rule as experiments/j4_policy_analyse.py)
    held = {}
    for v in IOM_VIDEOS:
        rest = [x for x in IOM_VIDEOS if x != v]
        best = max(("V0", "V4", "V1", "V2", "V3"), key=lambda k: np.mean([j4[k][(IOM, x)] for x in rest]))
        held[v] = (best, j4[best][(IOM, v)])
    lovo = float(np.mean([h[1] for h in held.values()]))
    mac("LovoIOM", f3(lovo))
    mac("VzeroIOM", f3(cat_mean(j4["V0"], IOM)))
    mac("VfourIOM", f3(cat_mean(j4["V4"], IOM)))
    mac("VoneIOM", f3(cat_mean(j4["V1"], IOM)))
    mac("OffIOM", f3(cat_mean(off, IOM)))
    mac("OracleIOM", f3(cat_mean(oracle, IOM)))
    for label, key in BASELINES:
        if label in bl:
            mac(f"{key.capitalize()}IOM", f3(cat_mean(bl[label], IOM)))
            mac(f"{key.capitalize()}Dev", f3(np.mean([cat_mean(bl[label], c) for c in DEV])))
    gap =(lovo - cat_mean(j4["V0"], IOM)) / (cat_mean(oracle, IOM) - cat_mean(j4["V0"], IOM))
    mac("GapClosed", f"{100 * gap:.0f}")
    for k, name in (("V0", "Vzero"), ("V2", "Vtwo"), ("V1", "Vone"), ("V4", "Vfour")):
        mac(f"{name}Dev", f3(np.mean([cat_mean(j4[k], c) for c in DEV])))
    off_dev_file = runs / "paper_off_dev" / "cm.csv"
    assert (runs / "paper_off_dev" / "summary.json").exists(), "run the frozen no-feedback development split first"
    mac("OffDev", f3(np.mean([cat_mean(F(cms_from_csv(off_dev_file)), c) for c in DEV])))
    fig_policy(j4, bl, np.mean([cat_mean(F(cms_from_csv(off_dev_file)), c) for c in DEV]))
    for name, val in OFFICIAL_IOM.items():
        pass

    # Table: IOM per video (extended: with the baselines; letter: the loop settings only)
    ours = [("Off", off), ("V0", j4["V0"]), ("V2$^{\\ast}$", None), ("Orc.$^\\dagger$", oracle)]
    for name, cols in (("tab_iom", ours + list(bl.items())), ("tab_iom_short", ours)):
        out = ["\\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", "\\toprule",
               "Video & " + " & ".join(c for c, _ in cols) + " \\\\", "\\midrule"]
        for v in IOM_VIDEOS:
            vals = []
            for c, fs in cols:
                vals.append(f3(held[v][1]) if fs is None else f3(fs[(IOM, v)]))
            out.append(f"{v} & " + " & ".join(vals) + " \\\\")
        means = [f3(lovo) if fs is None else f3(cat_mean(fs, IOM)) for _, fs in cols]
        out += ["\\midrule", "Mean & " + " & ".join(means) + " \\\\", "\\bottomrule", "\\end{tabular}"]
        (GEN / f"{name}.tex").write_text("\n".join(out) + "\n", encoding="utf8")

    # Table: development split per category
    cols = [("Off", F(cms_from_csv(runs / "paper_off_dev" / "cm.csv")) if (runs / "paper_off_dev" / "summary.json").exists()
             else F(cms_from_csv(runs / "full_v1_feedback_off" / "cm.csv")), ""),
            ("V0", j4["V0"], ""), ("V1", j4["V1"], ""), ("V2", j4["V2"], "")] + [(k, v, "") for k, v in bl.items()]
    out = ["\\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", "\\toprule",
           "Category & " + " & ".join(c for c, _, _ in cols) + " \\\\", "\\midrule"]
    for c in DEV:
        out.append(f"{CAT_SHORT[c]} & " + " & ".join(f3(cat_mean(fs, c)) for _, fs, _ in cols) + " \\\\")
    out += ["\\midrule", "Mean & " + " & ".join(f3(np.mean([cat_mean(fs, c) for c in DEV])) for _, fs, _ in cols) + " \\\\",
            "\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_dev.tex").write_text("\n".join(out) + "\n", encoding="utf8")

    # Table: official context (IOM)
    out = ["\\begin{tabular}{@{}lr@{}}", "\\toprule", "Method (official results) & IOM $F$ \\\\", "\\midrule"]
    for name, val in OFFICIAL_IOM.items():
        out.append(f"{name} & {val:.3f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_official.tex").write_text("\n".join(out) + "\n", encoding="utf8")
    for name, val in OFFICIAL_IOM.items():
        mac(OFFICIAL_KEYS[name], f3(val))

    # Admissibility statistics (same test as the protocol)
    from scipy.stats import wilcoxon
    dev_keys = sorted(k for k in j4["V0"] if k[0] in DEV)
    for k, name in (("V1", "Vone"), ("V2", "Vtwo"), ("V4", "Vfour")):
        d = np.array([j4[k][x] - j4["V0"][x] for x in dev_keys])
        mac(f"{name}DevGain", f"{d.mean():+.3f}")
        mac(f"{name}DevP", f"{wilcoxon(d, alternative='less').pvalue:.2f}")
    # also the verifier's improvement over V0 on the development split, two-sided
    d = np.array([j4["V2"][x] - j4["V0"][x] for x in dev_keys])
    mac("VtwoDevPtwo", f"{wilcoxon(d).pvalue:.3f}")

    # Front-end grid (J2)
    summ = json.loads((RES / "j2" / "summary.json").read_text())
    sel = next(r for r in summ if r["config"] == "mp80000_pfa0.01_med5_stab0")
    mac("JtwoSelDev", f3(sel["dev_F"]))
    mac("JtwoConfigs", str(len(summ)))
    mac("JtwoRefDev", f3(np.mean([cat_mean(F(cms_from_csv(runs / "full_v1_feedback_on" / "cm.csv")), c) for c in DEV])))
    grid = {r["config"]: r["dev_F"] for r in summ}

    def main_effect(pattern_a: str, pattern_b: str) -> float:
        diffs = [grid[k] - grid[k.replace(pattern_a, pattern_b)] for k in grid if pattern_a in k]
        return float(np.mean(diffs))
    mac("JtwoMedEffect", f"{main_effect('_med5_', '_med0_'):+.3f}")
    mac("JtwoResEffect", f"{main_effect('mp80000', 'mp20000'):+.3f}")
    mac("JtwoStabEffect", f"{main_effect('_stab1', '_stab0'):+.3f}")
    mac("JtwoPfaEffect", f"{main_effect('pfa0.01_', 'pfa0.0001_'):+.3f}")

    # Held-out categories (D24), if available
    hfile = RES / "heldout" / "raw.csv"
    if hfile.exists() and (RES / "heldout" / "done.json").exists():
        hv = {v: F(cms_from_csv(hfile, v)) for v in ("V2", "V0", "off")}
        cats_all = (*DEV, IOM, *HELD)
        ours = {k: v for k, v in j4["V2"].items()}
        ours.update(hv["V2"])
        v0 = dict(j4["V0"]); v0.update(hv["V0"])
        offa = dict(F(cms_from_csv(runs / "paper_off" / "cm.csv")))          # frozen front end, no feedback
        offa.update(F(cms_from_csv(runs / "paper_off_dev" / "cm.csv")))
        offa.update(hv["off"])
        cols = [("V2", ours), ("V0", v0), ("No fb.", offa)] + list(bl.items())
        fig_categories({"V2": ours, "No fb.": offa, **bl})
        out = ["\\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", "\\toprule",
               "Category & " + " & ".join(c for c, _ in cols) + " \\\\", "\\midrule"]
        for c in cats_all:
            row = []
            for _, fs in cols:
                vals = [f for (cc, _), f in fs.items() if cc == c]
                row.append(f3(np.mean(vals)) if len(vals) == len(cdnet.list_videos(str(cdnet_root / "dataset"), [c])) else "--")
            out.append(f"{CAT_SHORT[c]} & " + " & ".join(row) + " \\\\")
        overall = []
        for _, fs in cols:
            per = []
            for c in cats_all:
                vals = [f for (cc, _), f in fs.items() if cc == c]
                if len(vals) == len(cdnet.list_videos(str(cdnet_root / "dataset"), [c])):
                    per.append(np.mean(vals))
            overall.append(f3(np.mean(per)) if len(per) == len(cats_all) else "--")
        out += ["\\midrule", "Overall (11 cat.) & " + " & ".join(overall) + " \\\\", "\\bottomrule", "\\end{tabular}"]
        (GEN / "tab_overall.tex").write_text("\n".join(out) + "\n", encoding="utf8")
        mac("HeldAvailable", "1")
        mac("OverallVtwo", overall[0])
        mac("OverallVzero", overall[1])
        keys = ["Off"] + [dict(BASELINES)[k].capitalize() for k in bl]
        for name, val in zip(keys, overall[2:]):
            if val != "--":
                mac(f"Overall{name}", val)
        mac("HeldVtwo", f3(np.mean([cat_mean(hv["V2"], c) for c in HELD])))
        mac("HeldVzero", f3(np.mean([cat_mean(hv["V0"], c) for c in HELD])))
        mac("HeldOff", f3(np.mean([cat_mean(hv["off"], c) for c in HELD])))

        def held_mean(fs):
            per = []
            for c in HELD:
                vals = [f for (cc, _), f in fs.items() if cc == c]
                if len(vals) != len(cdnet.list_videos(str(cdnet_root / "dataset"), [c])):
                    return None
                per.append(np.mean(vals))
            return f3(np.mean(per))
        for label, fs in bl.items():
            hm = held_mean(fs)
            if hm is not None:
                mac(f"Held{dict(BASELINES)[label].capitalize()}", hm)
    else:
        mac("HeldAvailable", "0")


def retention() -> None:
    p = RES / "e09c_frozen" / "age_profiles.csv"
    rows = list(csv.DictReader(open(p)))
    tags = {"paper_off": "No feedback", "j4_V0": "V0", "j4_V2": "V2 (verifier)", "paper_oracle": "Oracle masks"}
    agg: dict[str, dict] = {}
    for r in rows:
        a = agg.setdefault(r["tag"], {})
        key = (float(r["age_lo_s"]), float(r["age_hi_s"]))
        s = a.setdefault(key, np.zeros(4))
        s += [int(r["tp"]), int(r["fn"]), int(r["fp"]), int(r["tn"])]
    fig, ax = plt.subplots(figsize=(style.COLUMN, 1.5))
    styles = {"paper_off": (style.GREY, ":"), "j4_V0": (style.ORANGE, "--"), "j4_V2": (style.BLUE, "-"),
              "paper_oracle": (style.INK, "-.")}
    for tag, label in tags.items():
        bins = sorted(k for k in agg[tag] if math.isfinite(k[1]) and (agg[tag][k][0] + agg[tag][k][1]) > 0)
        rec = [agg[tag][k][0] / (agg[tag][k][0] + agg[tag][k][1]) for k in bins]
        color, ls = styles[tag]
        ax.plot(range(len(bins)), rec, ls, color=color, marker="o", ms=3, label=label)
        labels = [f"{k[0]:g}--{k[1]:g}" for k in bins]
        if tag == "j4_V2":
            r2 = dict(zip(bins, rec))
        if tag == "paper_off":
            r0 = dict(zip(bins, rec))
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([lb.replace("--", "–") for lb in labels])
    ax.set_xlabel("time since the pixel became foreground (s)")
    ax.set_ylabel("recall")
    ax.set_ylim(0, 1)
    ax.legend(ncol=2, loc="upper right")
    fig.tight_layout(pad=0.3)
    style.save(fig, FIG / "fig_retention.pdf")
    k10 = next(k for k in r2 if k[0] == 10.0)
    k3 = next(k for k in r2 if k[0] == 3.0)
    mac("RetVtwoTen", f"{r2[k10]:.2f}")
    mac("RetOffTen", f"{r0[k10]:.2f}")
    mac("RetVtwoThree", f"{r2[k3]:.2f}")
    mac("RetOffThree", f"{r0[k3]:.2f}")
    # ghosts: false-positive rate on pixels vacated 10-30 s earlier (same bins, by time since departure)
    for tag, name in (("paper_off", "Off"), ("j4_V2", "Vtwo")):
        fp, tn = agg[tag][k10][2], agg[tag][k10][3]
        mac(f"RetGhost{name}Ten", f"{fp / (fp + tn):.3f}")



def retention_per_video() -> None:
    """Appendix figure: recall by foreground age, per IOM video (Off, V0, V2)."""
    rows = list(csv.DictReader(open(RES / "e09c_frozen" / "age_profiles.csv")))
    tags = (("paper_off", "no feedback", style.GREY, ":"), ("j4_V0", "V0", style.ORANGE, "--"),
            ("j4_V2", "V2", style.BLUE, "-"))
    fig, axes = plt.subplots(2, 3, figsize=(style.DOUBLE * 0.85, 2.9), sharey=True)
    for ax, v in zip(axes.flat, IOM_VIDEOS):
        for tag, label, color, ls in tags:
            sel = [r for r in rows if r["tag"] == tag and r["video"] == v and math.isfinite(float(r["age_hi_s"]))]
            sel.sort(key=lambda r: float(r["age_lo_s"]))
            xs, ys = [], []
            for i, r in enumerate(sel):
                tp, fn = int(r["tp"]), int(r["fn"])
                if tp + fn > 0:
                    xs.append(i)
                    ys.append(tp / (tp + fn))
            ax.plot(xs, ys, ls, color=color, marker="o", ms=2.5, lw=1.0, label=label)
        labels = [f"{float(r['age_lo_s']):g}–{float(r['age_hi_s']):g}" for r in sel]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=5.4)
        ax.set_title(v, fontsize=6.6, pad=2)
        ax.set_ylim(0, 1.02)
    for ax in axes[1]:
        ax.set_xlabel("time since foreground (s)", fontsize=6.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("recall", fontsize=6.2)
    axes[0, 0].legend(loc="lower left", fontsize=5.8)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
    style.save(fig, FIG / "fig_retention_videos.pdf")


# ----------------------------------------------------------------------------- new figures

QUAL_ROWS_LETTER = ("sofa", "streetLight", "abandonedBox")


def fig_mechanism() -> None:
    """Fig.: residual contrast of a stopped target vs the law (experiments/e01_traces.py)."""
    meta = json.loads((RES / "e01_traces" / "meta.json").read_text())
    clean_rank = np.array(meta["clean_rank"])
    for side, name in ((4, "Small"), (32, "Large")):
        a = np.loadtxt(RES / "e01_traces" / f"side{side}.csv", delimiter=",", skiprows=1)
        mac(f"Trace{name}Meas", str(int(np.argmax(a[:, 1] < meta["kappa_det"]))))
        mac(f"Trace{name}Pred", str(int(np.argmax(a[:, 3] < meta["kappa_det"]))))
        mac(f"Trace{name}Area", str(side * side))
    mac("TraceLargeCross", str(meta["side32_pred_crossing"]))
    span = 60
    text = {"en": ("measured", "predicted (Lemma 2)", "predicted\ncrossing", "no target", "with target",
                   "frames since the stop", r"residual contrast ($\sigma$)", "counted rank", r"\mathrm{det}",
                   "fig_mechanism.pdf"),
            "tr": ("ölçülen", "öngörülen", "öngörülen\nrank artışı", "nesnesiz", "nesneli",
                   "duruştan sonraki kare", r"sapma ($\sigma$)", "rank", "0", "fig_mechanism_tr.pdf")}
    for meas, pred, crossing, without, with_t, xlabel, ytop, ybot, sub, out in text.values():
        fig, axes = plt.subplots(2, 2, figsize=(style.COLUMN, 1.5 if out.endswith("_tr.pdf") else 1.9), sharex=True,
                                 gridspec_kw={"height_ratios": (2.4, 1.0), "hspace": 0.12, "wspace": 0.12})
        for col, side in enumerate((4, 32)):
            a = np.loadtxt(RES / "e01_traces" / f"side{side}.csv", delimiter=",", skiprows=1)
            k, zm, rank, zp = a[:span, 0], a[:span, 1], a[:span, 2], a[:span, 3]
            top, bot = axes[0, col], axes[1, col]
            top.axhline(meta["kappa_det"], color=style.GREY, lw=0.8, ls=":")
            top.plot(k, zm, color=style.BLUE, label=meas)
            top.plot(k, zp, color=style.ORANGE, ls="--", label=pred)
            cross = meta[f"side{side}_pred_crossing"]
            if 0 <= cross < span:
                top.axvline(cross, color=style.INK, lw=0.7, ls="-.")
                top.text(cross + 1.5, 6.9, crossing, fontsize=6.2, color=style.INK, va="top")
            top.set_ylim(0, 11)
            top.set_yticks([0, 5, 10])
            top.set_title(rf"$|\Omega|={side * side}$", pad=2)
            bot.step(k, clean_rank[:span], where="post", color=style.GREY, lw=0.9, label=without)
            bot.step(k, rank, where="post", color=style.BLUE, lw=0.9, label=with_t)
            bot.set_ylim(0.5, 4.5)
            bot.set_yticks([1, 2, 3, 4])
            bot.set_xlabel(xlabel)
        axes[0, 0].text(span - 1, meta["kappa_det"] + 0.25, rf"$\kappa_{{{sub}}}$", ha="right", fontsize=6.5,
                        color=style.MUTED)
        axes[0, 0].set_ylabel(ytop)
        axes[1, 0].set_ylabel(ybot)
        axes[0, 1].tick_params(labelleft=False)
        axes[1, 1].tick_params(labelleft=False)
        axes[0, 1].legend(loc="center", bbox_to_anchor=(0.52, 0.2), handlelength=1.3, handletextpad=0.4,
                          borderaxespad=0.1, fontsize=6.0)
        axes[1, 0].legend(*axes[1, 1].get_legend_handles_labels(), loc="upper left", handlelength=1.2, ncol=2,
                          columnspacing=0.8, borderaxespad=0.1)
        style.save(fig, FIG / out)


def fig_iom_bars() -> None:
    """Fig.: IOM F-measure of every method compared (macros must exist)."""
    rows = [("V2 (verified loop)", float(macros["VtwoIOM"]), style.BLUE),
            ("Detector boxes only", float(macros["DonlyIOM"]), style.BLUE),
            ("V5 (re-verifying)", float(macros["VfiveIOM"]), style.BLUE),
            ("V0 (loop, no verifier)", float(macros["VzeroIOM"]), style.ORANGE),
            ("No feedback", float(macros["OffIOM"]), style.GREY)]
    rows += [(label, float(macros[f"{key.capitalize()}IOM"]), style.AQUA) for label, key in BASELINES]
    rows += [(name.replace("--", "–").replace("$^\\S$", " (net.)") + "$^{\\ast}$", val, "#b9b8b2")
             for name, val in OFFICIAL_IOM.items()]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(style.COLUMN, 2.45))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], height=0.62, color=[r[2] for r in rows], edgecolor="white", linewidth=0.8)
    for yi, (_, v, _c) in zip(y, rows):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=6.2, color=style.INK)
    oracle = float(macros["OracleIOM"])
    ax.axvline(oracle, color=style.INK, lw=0.7, ls="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 0.98)
    ax.set_xlabel("F-measure, intermittent object motion (6 videos)")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=style.BLUE, label="with detector"),
                       Patch(color=style.AQUA, label="online subspace"),
                       Patch(color=style.ORANGE, label="no verifier"),
                       Patch(color="#b9b8b2", label=r"official$^{\ast}$"),
                       Patch(color=style.GREY, label="no feedback"),
                       Line2D([], [], color=style.INK, lw=0.7, ls="--", label=f"oracle ({oracle:.3f})")],
              loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=3, handlelength=1.1, borderaxespad=0.1,
              columnspacing=0.9, labelspacing=0.25)
    style.save(fig, FIG / "fig_iom_bars.pdf")


def fig_policy(j4, bl, off_dev) -> None:
    """Fig. (extended): development F vs IOM F for every policy and baseline."""
    pts = [(k, np.mean([cat_mean(j4[k], c) for c in DEV]), cat_mean(j4[k], IOM), style.BLUE if k in ("V1", "V2", "V3")
            else style.ORANGE) for k in ("V0", "V4", "V1", "V2")]
    pts += [(label, np.mean([cat_mean(f, c) for c in DEV]), cat_mean(f, IOM), style.AQUA) for label, f in bl.items()]
    pts.append(("no feedback", off_dev, float(macros["OffIOM"]), style.GREY))
    j11 = RES / "j11" / "analysis.json"
    if j11.exists():
        summ = json.loads(j11.read_text())["policies"]["summary"]
        pts += [("V5$^\\ast$", summ["V5"]["dev"], summ["V5"]["iom"], style.BLUE),
                ("detector only$^\\ast$", summ["DONLY"]["dev"], summ["DONLY"]["iom"], style.BLUE)]
    fig, ax = plt.subplots(figsize=(style.COLUMN, 2.0))
    offsets = {"V0": (5, -3, "left"), "OR-PCA": (-3, 5, "center"), "no feedback": (0, -10, "center"),
               "NORST": (-4, 4, "right"), "V5$^\\ast$": (4, -8, "left"), "detector only$^\\ast$": (-4, 4, "right")}
    for name, x, y, c in pts:
        ax.scatter([x], [y], s=26, color=c, edgecolors="white", linewidths=0.8, zorder=3)
        label = name + (" = V3" if name == "V2" else "")
        dx, dy, ha = offsets.get(name, (4, 3, "left"))
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=style.INK,
                    ha=ha)
    ax.set_xlabel("development split, mean F-measure (25 videos)")
    ax.set_ylabel("IOM F-measure")
    ax.set_xlim(0.43, 0.73)
    ax.set_ylim(0.20, 0.70)
    style.save(fig, FIG / "fig_policy.pdf")


def fig_categories(cols) -> None:
    """Fig. (extended): F-measure per category: verified loop, no feedback, best online baseline."""
    names = {"V2": "verified loop (V2)", "No fb.": "no feedback"}
    cats = (*DEV, IOM, *HELD)
    fig, ax = plt.subplots(figsize=(style.COLUMN, 2.6))
    for i, c in enumerate(cats):
        y = len(cats) - 1 - i
        vals = {k: np.mean([f for (cc, _), f in fs_.items() if cc == c]) for k, fs_ in cols.items()}
        base = {k: v for k, v in vals.items() if k in dict(BASELINES)}
        best = max(base, key=base.get)
        ax.plot([min(vals["V2"], vals["No fb."], base[best]), max(vals["V2"], vals["No fb."], base[best])], [y, y],
                color=style.GRID, lw=2.2, zorder=1, solid_capstyle="round")
        ax.scatter([vals["No fb."]], [y], s=20, color=style.GREY, zorder=3, edgecolors="white", linewidths=0.6,
                   label=names["No fb."] if i == 0 else None)
        ax.scatter([base[best]], [y], s=20, color=style.AQUA, zorder=3, edgecolors="white", linewidths=0.6,
                   label="best online baseline" if i == 0 else None)
        ax.annotate(best, (base[best], y), xytext=(0, 4.2), textcoords="offset points", ha="center", fontsize=5.4,
                    color=style.MUTED)
        ax.scatter([vals["V2"]], [y], s=24, color=style.BLUE, zorder=4, edgecolors="white", linewidths=0.6,
                   label=names["V2"] if i == 0 else None)
    for yline in (len(cats) - len(DEV) - 0.5, len(HELD) - 0.5):
        ax.axhline(yline, color=style.MUTED, lw=0.4)
    for ymid, text in ((len(cats) - (len(DEV) + 1) / 2, "development"), (len(HELD), "test"),
                       ((len(HELD) - 1) / 2, "held out")):
        ax.text(0.065, ymid, text, rotation=90, va="center", ha="left", fontsize=5.8, color=style.MUTED,
                style="italic")
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([CAT_SHORT[c].replace("\\ ", " ") for c in reversed(cats)])
    ax.set_xlim(0.05, 0.85)
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.set_xlabel("F-measure (category mean)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.1, columnspacing=0.9,
              borderaxespad=0.1)
    style.save(fig, FIG / "fig_categories.pdf")


def _error_map(img, gt, det):
    """Dimmed grey frame; TP blue, FN orange, FP aqua; ignored labels left as the frame."""
    rgb = np.repeat((0.35 + 0.45 * img / 255.0)[..., None], 3, axis=2)
    pos, neg = gt == cdnet.MOTION, gt <= cdnet.SHADOW
    for mask, hexc in ((pos & det, style.BLUE), (pos & ~det, style.ORANGE), (neg & det, style.AQUA)):
        rgb[mask] = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return rgb


def fig_qualitative(cdnet_root: pathlib.Path, videos, out_name) -> dict:
    """Fig.: error maps at the frame with the most ground-truth pixels stopped >= 3 s (method-blind)."""
    from PIL import Image
    runs = cdnet_root / "runs"
    tags = (("paper_off", "no feedback"), ("j4_V0", "V0"), ("j4_V2", "V2 (verified)"))
    chosen = {}
    vids = {v.name: v for v in cdnet.list_videos(str(cdnet_root / "dataset"), [IOM])}
    rows = []
    for name in videos:
        v = vids[name]
        age, best = None, (0, -1)
        for i in range(1, v.last + 1):
            g = cdnet._read_png(v.gt_file(i))
            g = g[..., 0] if g.ndim == 3 else g
            age = np.zeros(g.shape, np.int64) if age is None else age
            age = np.where(g == cdnet.MOTION, age + 1, 0)
            if i >= v.first and int((age >= 90).sum()) > best[0]:
                best = (int((age >= 90).sum()), i)
        i = best[1]
        chosen[name] = i
        img = np.asarray(Image.open(pathlib.Path(v.path) / "input" / f"in{i:06d}.jpg").convert("L"), float)
        gt = cdnet._read_png(v.gt_file(i))
        gt = gt[..., 0] if gt.ndim == 3 else gt
        panels = [np.repeat((img / 255.0)[..., None], 3, axis=2)]
        gvis = np.full(gt.shape + (3,), 0.0)
        gvis[gt == cdnet.MOTION] = 1.0
        gvis[(gt == 85) | (gt == 170)] = 0.55
        panels.append(gvis)
        for tag, _ in tags:
            m = cdnet._read_png(runs / tag / IOM / name / f"bin{i:06d}.png")
            m = (m[..., 0] if m.ndim == 3 else m) > 0
            panels.append(_error_map(img, gt, m))
        rows.append((name, i, panels, gt.shape))
    titles = ["input", "ground truth"] + [t[1] for t in tags]
    # explicit layout in inches: equal gaps between all panels, row labels left, legend below
    width = style.DOUBLE if len(videos) > 3 else style.COLUMN
    left, top, bottom, gap = 0.30, 0.15, 0.20, 0.025
    cell_w = (width - left - 4 * gap) / 5
    heights = [cell_w * sh[0] / sh[1] for *_, sh in rows]
    height = top + sum(heights) + gap * (len(rows) - 1) + bottom
    fig = plt.figure(figsize=(width, height))
    y = height - top
    for (name, i, panels, _), h in zip(rows, heights):
        y -= h
        for c, pnl in enumerate(panels):
            x = left + c * (cell_w + gap)
            ax = fig.add_axes((x / width, y / height, cell_w / width, h / height))
            ax.imshow(pnl, interpolation="nearest", aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if y + h > height - top - 1e-6:
                ax.set_title(titles[c], fontsize=6.4, pad=2)
            if c == 0:
                ax.set_ylabel(name, fontsize=5.8, labelpad=2)
        y -= gap
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=style.BLUE, label="detected (TP)"), Patch(color=style.ORANGE, label="missed (FN)"),
                        Patch(color=style.AQUA, label="false alarm (FP)")],
               loc="lower center", ncol=3, fontsize=6.2, handlelength=1.0, borderaxespad=0.0,
               bbox_to_anchor=((left + (width - left) / 2) / width, 0.0))
    fig.savefig(FIG / out_name, dpi=300, metadata={"CreationDate": None})
    plt.close(fig)
    return chosen


def extended_tables(cdnet_root: pathlib.Path) -> None:
    runs = cdnet_root / "runs"
    # J1 (diagnostic, default front-end before J2): policy decomposition and coverage
    tags = [("Off", "w4_feedback_off", None), ("P0", "w4b_feedback_on_anchor", "real"),
            ("No expiry", "abl_noexpiry", "noexpiry"), ("No motion rule", "abl_nomotionreq", "nomotionreq"),
            ("Both relaxed", "abl_noexpiry_nomotionreq", "both"), ("Oracle$^\\dagger$", "diag_oracle_protect", "oracle")]
    out = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
           "Policy & IOM $F$ & Baseline $F$ & Coverage & Lock-in share \\\\", "\\midrule"]
    for name, tag, cov in tags:
        fs = F(cms_from_csv(runs / tag / "cm.csv"))
        if cov:
            d = json.loads((RES / "p05" / f"{cov}.json").read_text())
            s = {k: sum(a[k] for a in d.values()) for k in next(iter(d.values()))}
            c_txt = f"{s['covered'] / s['old_fg']:.2f}"
            l_txt = f"{s['lockin_fp'] / s['fp_total']:.2f}"
        else:
            c_txt = l_txt = "--"
        out.append(f"{name} & {f3(cat_mean(fs, IOM))} & {f3(cat_mean(fs, 'baseline'))} & {c_txt} & {l_txt} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_j1.tex").write_text("\n".join(out) + "\n", encoding="utf8")

    # Policy variants with the admissibility statistics
    from scipy.stats import wilcoxon
    j4 = {v: F(cms_from_csv(RES / "j4_policy" / "raw.csv", v)) for v in ("V0", "V4", "V1", "V2", "V3")}
    dev_keys = sorted(k for k in j4["V0"] if k[0] in DEV)
    desc = {"V0": "no verifier; motion rule; $T_p=15$\\,s", "V4": "no verifier; relaxed; $T_p=\\infty$",
            "V1": "verifier; motion rule; $T_p=15$\\,s", "V2": "verifier; no motion rule; $T_p=15$\\,s",
            "V3": "verifier; no motion rule; $T_p=\\infty$"}
    out = ["\\begin{tabular}{@{}llrrrr@{}}", "\\toprule",
           "Id & Policy & Dev.\\ $F$ & Paired gain & $p_{\\mathrm{worse}}$ & IOM $F$ \\\\", "\\midrule"]
    for v in ("V0", "V4", "V1", "V2", "V3"):
        devF = np.mean([cat_mean(j4[v], c) for c in DEV])
        if v == "V0":
            gain, pw = "--", "--"
        else:
            dd = np.array([j4[v][x] - j4["V0"][x] for x in dev_keys])
            gain, pw = f"${dd.mean():+.3f}$", f"{wilcoxon(dd, alternative='less').pvalue:.2f}"
        out.append(f"{v} & {desc[v]} & {f3(devF)} & {gain} & {pw} & {f3(cat_mean(j4[v], IOM))} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_policy.tex").write_text("\n".join(out) + "\n", encoding="utf8")

    # P03: lock-in under the speed-based clock (pre-fix code)
    txt = read_any(RES / "p03" / "parking_speed_clock.txt").splitlines()
    spans: dict[int, dict] = {}
    for ln in txt:
        m = re.match(r"frame (\d+):", ln)
        if not m:
            continue
        fr = int(m.group(1))
        for part in ln.split("|", 1)[1].split(";"):
            mm = re.search(r"#(\d+) age\s+([0-9.]+)s still\s+([0-9.]+)s static ([0-9.]+)", part)
            if mm:
                tid = int(mm.group(1))
                s = spans.setdefault(tid, {"first": fr, "last": fr, "age": 0.0, "static": [], "still": []})
                s["last"] = fr
                s["age"] = max(s["age"], float(mm.group(2)))
                s["still"].append(float(mm.group(3)))
                s["static"].append(float(mm.group(4)))
    tid, s = max(spans.items(), key=lambda kv: kv[1]["last"] - kv[1]["first"])
    mac("PthreeAge", f"{s['age']:.0f}")
    mac("PthreeStillMax", f"{max(s['still']):.1f}")
    mac("PthreeStaticLo", f"{min(x for x in s['static'] if x > 0):.2f}")
    mac("PthreeStaticHi", f"{max(s['static']):.2f}")


def verifier_latency() -> None:
    d = json.loads((RES / "p08" / "latency.json").read_text())
    mac("VerifyStillMax", f"{max(v['longest_unverified_still_s'] for v in d.values()):.1f}")


def failure_diagnostics(cdnet_root: pathlib.Path) -> None:
    d = json.loads((RES / "p09" / "failures.json").read_text())
    raw = {(r["variant"], r["video"]): r for r in csv.DictReader(open(RES / "j4_policy" / "raw.csv"))}
    off = {r["video"]: r for r in csv.DictReader(open(cdnet_root / "runs" / "paper_off" / "cm.csv"))}
    mac("PnineTramFPx", f"{int(raw[('V2', 'tramstop')]['FP']) / int(off['tramstop']['FP']):.0f}")
    mac("PnineTramLockin", f"{100 * d['tramstop']['lockin_share_of_fp']:.0f}")
    mac("PnineBoxCoverage", f"{100 * d['abandonedBox']['coverage']:.0f}")
    mac("PnineCovOtherMin", f"{100 * min(a['coverage'] for k, a in d.items() if k != 'abandonedBox'):.0f}")


def baseline_times() -> str:
    parts = [f"\\Time{key.capitalize()}Mean\\,ms ({label})" for label, key in BASELINES
             if f"Time{key.capitalize()}Mean" in macros]
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]


def tuning() -> None:
    """J03 amendments 3-4: lambda grids on the development split and the incPCP validation."""
    sel = json.loads((RES / "b02_lambda_selection.json").read_text())
    val = json.loads((RES / "b02_incpcp_validation.json").read_text())
    grid = sorted({g for key in ("orpca", "incpcp") for g in sel[key]["dev_F"]}, key=float)
    out = ["\\begin{tabular}{@{}l" + "r" * len(grid) + "@{}}", "\\toprule",
           "$\\lambda$ & " + " & ".join(grid) + " \\\\", "\\midrule"]
    for label, key in (("OR-PCA", "orpca"), ("incPCP", "incpcp")):
        cells = []
        for g in grid:
            if g not in sel[key]["dev_F"]:
                cells.append("--")
                continue
            v = f"{sel[key]['dev_F'][g]:.3f}"
            cells.append(f"\\textbf{{{v}}}" if float(g) == sel[key]["selected"] else v)
        out.append(f"{label}, development & " + " & ".join(cells) + " \\\\")
    out.append("incPCP, \\emph{highway}$^\\ddagger$ & "
               + " & ".join(f"{val['runs'][g]['native']['F']:.3f}" for g in grid) + " \\\\")
    # E14(b): the same rule at 80 000 cells with the 5x5 majority filter (experiments/e14_select.py)
    s80 = RES / "e14" / "selection.json"
    if s80.exists():
        e = json.loads(s80.read_text())
        out.append("\\midrule")
        for label, key in (("OR-PCA", "orpca"), ("incPCP", "incpcp")):
            d = e.get(key, {})
            used = set(d.get("evaluated_by_rule", []))
            cells = []
            for g in grid:
                g80 = f"{float(g):g}"
                if g80 not in d.get("dev_F_post", {}):
                    cells.append("--")
                    continue
                v = f"{d['dev_F_post'][g80]:.3f}"
                if d.get("selected") is not None and float(g) == d["selected"]:
                    v = f"\\textbf{{{v}}}"
                elif g80 not in used:
                    v = f"({v})"
                cells.append(v)
            out.append(f"{label}, dev., 80k + filter & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_tuning.tex").write_text("\n".join(out) + "\n", encoding="utf8")
    mac("OrpcaLambda", f"{sel['orpca']['selected']:g}")
    mac("IncpcpLambda", f"{sel['incpcp']['selected']:g}")
    mac("IncpcpPaperF", f"{val['paper_F']:.4f}")
    chosen = f"{sel['incpcp']['selected']:g}"
    mac("IncpcpValF", f"{val['runs'][chosen]['native']['F']:.3f}")


def timing_and_heldout_paragraph() -> None:
    # Three sentences, usable separately (the letter omits the baselines, which its table shows):
    # \HeldOutText, \HeldBaselinesText, \CostText; \HeldOutParagraph joins all three.
    held = base = cost = ""
    tfile = RES / "timing_idle" / "summary.json"
    if tfile.exists():
        tm = json.loads(tfile.read_text())
        for k, v in tm.items():
            mac(k, v)
        cost = ("\\emph{Cost.} On one idle desktop core (one thread), on three IOM videos at their full "
                "$320\\times240$ resolution, the pipeline takes \\TimeVzeroMean\\,ms per frame on average "
                "(95th percentile \\TimeVzeroPninetyfive\\,ms) without the verifier and \\TimeVtwoMean\\,ms "
                                "(\\TimeVtwoPninetyfive\\,ms) with it"
                + ("; the detector-only variant DO takes \\TimeDonlyMean\\,ms (\\TimeDonlyPninetyfive\\,ms)"
                   if "TimeDonlyMean" in tm else "")
                + "; on the same videos at $160\\times120$, the baselines take "
                + baseline_times() + " in MATLAB.")
    if macros.get("HeldAvailable") == "1":
        held = ("\\emph{Held-out categories.} On the 22 videos of the five categories added in 2014, evaluated "
                "once, the mean F-measure is \\HeldVtwo{} with the verified loop, \\HeldVzero{} for V0 and "
                "\\HeldOff{} without feedback: there the verified loop is on a par with no feedback, whereas "
                "the unverified loop loses. Over all 11 categories the verified loop reaches \\OverallVtwo{} "
                "(V0: \\OverallVzero; no feedback: \\OverallOff).")
        names = [(label, key.capitalize()) for label, key in BASELINES if f"Held{key.capitalize()}" in macros]
        if names:
            def listing(prefix):
                parts = [f"\\{prefix}{k}{{}} ({label})" for label, k in names]
                return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
            base = f"On the held-out categories the baselines reach {listing('Held')}."
            if all(f"Overall{k}" in macros for _, k in names):
                base = base[:-1] + f", and over all 11 categories {listing('Overall')}."
    mac("HeldOutText", held)
    mac("HeldBaselinesText", base)
    mac("CostText", cost)
    mac("HeldOutParagraph", " ".join(p for p in (held, base, cost) if p))


def readme_results() -> None:
    """Write the README's results table between its marker comments (same numbers as the papers)."""
    readme = PKG / "README.md"
    if not readme.exists():
        return
    m = macros
    rows = [
        ("Verified loop V2 (frozen; ours)", m["VtwoIOM"], m["VtwoDev"], m["HeldVtwo"], m["OverallVtwo"],
         m["TimeVtwoMean"]),
        ("Detector boxes only (post-freeze variant)", m["DonlyIOM"], m["DonlyDev"], "--", "--", "--"),
        ("Re-verifying loop V5 (post-freeze variant)", m["VfiveIOM"], m["VfiveDev"], "--", "--", "--"),
        ("Loop without verifier V0 (ours)", m["VzeroIOM"], m["VzeroDev"], m["HeldVzero"], m["OverallVzero"],
         m["TimeVzeroMean"]),
        ("No feedback (ours)", m["OffIOM"], m["OffDev"], m["HeldOff"], m["OverallOff"], "--"),
    ]
    for label, key in BASELINES:
        k = key.capitalize()
        rows.append((f"{label} (our run)", m[f"{k}IOM"], m[f"{k}Dev"], m[f"Held{k}"], m[f"Overall{k}"],
                     m[f"Time{k}Mean"]))
    lines = ["<!-- results:start (written by paper/scripts/make_artifacts.py; do not edit) -->",
             "| Method | IOM F (validation) | Development F | Held-out F | All 11 categories | ms/frame |",
             "|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    lines += ["",
              f"Oracle masks (diagnostic reference): IOM F {m['OracleIOM']}. Absorption law: median error "
              f"{m['EoneMedAbs']} frames over {m['EoneHead'].replace('{,}', ',')} synthetic runs, "
              f"{m['EoneWithinTwoPct']} % within a factor of two (90th-percentile relative error {m['EonePninety']}); "
              f"the accumulated-leak rule declares {m['EoneNever'].replace('{,}', ',')} absorbed runs never absorbed. "
              f"IOM is a validation category (also used for design diagnostics); exact paired p for V2 vs V0 on "
              f"IOM: {m['VtwoVsVzeroIomP']} (n = 6). Baselines here use the authors' foreground rules at <= 20,000 "
              "cells; equalised results are in the extended paper. Cost: one idle desktop "
              f"core; ours at 320x240 (V2 95th percentile {m['TimeVtwoPninetyfive']} ms, synchronous verifier), "
              "baselines at 160x120 in MATLAB.",
              "",
              "Clean tests on data never used in the design (protocols committed before the runs; "
              "`paper/steps/J12_v2_completion.md`):",
              "",
              "| Method | LASIESTA F | LASIESTA stopped-object recall | LASIESTA event recall | "
              "SBM-RGBD IntermittentMotion F | SBM-RGBD F, mean over five other categories* |",
              "|---|---|---|---|---|---|"]
    g = m.get
    for label, k in (("No feedback", "Off"), ("V0", "Vzero"), ("V2 (frozen)", "Vtwo"), ("Detector boxes only", "Donly")):
        lines.append(f"| {label} | {g(f'LasF{k}', '--')} | {g(f'LasSt{k}', '--')} | {g(f'LasEv{k}', '--')} | "
                     f"{g(f'SbmIm{k}', '--')} | {g(f'SbmFc{k}', '--')} |")
    lines.append(f"| SemanticBGS on the masks without feedback (segmentation network on every frame) | {g('LasFSem', '--')} | "
                 f"{g('LasStSem', '--')} | {g('LasEvSem', '--')} | {g('SbmImSem', '--')} | -- |")
    for label, key in BASELINES:
        k = key.capitalize()
        lines.append(f"| {label} (80k cells + filter) | {g(f'LasF{k}Eq', '--')} | {g(f'LasSt{k}Eq', '--')} | "
                     f"{g(f'LasEv{k}Eq', '--')} | {g(f'SbmIm{k}Eq', '--')} | {g(f'SbmFc{k}Eq', '--')} |")
    lines += ["", "LASIESTA: 20 static-camera sequences, three stops (a person twice, a bag); SBM-RGBD: RGB only, "
              "ground truth on a subset of frames; *the secondary categories except Bootstrapping, where NORST "
              "and incPCP cannot be initialised (no frame precedes its temporal ROI). "
              "Details, tests and diagnostics: Section 8 of the extended paper.",
              "<!-- results:end -->"]
    text = readme.read_text(encoding="utf8")
    start, end = text.find("<!-- results:start"), text.find("<!-- results:end -->")
    assert start >= 0 and end > start, "README.md lacks the results markers"
    end += len("<!-- results:end -->")
    readme.write_text(text[:start] + "\n".join(lines) + text[end:], encoding="utf8")


# ----------------------------------------------------------------------------- release 2.0.0 (J11)

def pfmt(p: float) -> str:
    """Exact p-values: three significant digits, or a bound below 0.001."""
    return "<0.001" if p < 0.001 else f"{p:.3g}"


def sdiff(x: float, nd: int = 3) -> str:
    """Signed difference without a negative zero."""
    t = f"{x:+.{nd}f}"
    return t[1:] if float(t) == 0 else t


def j11_results(cdnet_root: pathlib.Path) -> dict:
    """P10, V5, E12 (DONLY), E13 (T_p sweep) and E11 from experiments/j11_analyse.py."""
    a = json.loads((RES / "j11" / "analysis.json").read_text())
    pol, ver = a["policies"], a["verifier"]
    S, T = pol["summary"], pol["tests"]
    rep = pol["reproduction"]
    assert rep["V2log_cm_equal_j4_V2"] == rep["V2log_videos"] == 31, rep
    assert rep["V2log_iom_masks_diff"] == 0 and rep["OFFlog_iom_masks_diff"] == 0, rep
    mac("ReproVideos", str(rep["V2log_videos"]))
    mac("ReproIomFrames", f"{rep['V2log_iom_masks_same']:,}".replace(",", "{,}"))
    mac("ReproTpinf", f"{rep['TPinf_cm_equal_j4_V4']}")
    mac("VtwoIOM", f3(S["j4_V2"]["iom"]))
    for key, name in (("V5", "Vfive"), ("DONLY", "Donly")):
        mac(f"{name}IOM", f3(S[key]["iom"]))
        mac(f"{name}Dev", f3(S[key]["dev"]))
        for split, sname in (("iom", "Iom"), ("dev", "Dev")):
            t = T[f"{key}_vs_j4_V2_{split}"]
            mac(f"{name}VsVtwo{sname}Diff", f"{t['mean_diff']:+.3f}")
            mac(f"{name}VsVtwo{sname}P", pfmt(t["p_two_sided"]))
            mac(f"{name}VsVtwo{sname}Wins", f"{t['wins']}")
            t = T[f"{key}_vs_j4_V0_{split}"]
            mac(f"{name}VsVzero{sname}Diff", f"{t['mean_diff']:+.3f}")
            mac(f"{name}VsVzero{sname}P", pfmt(t["p_two_sided"]))
    for (x, y), name in ((("j4_V2", "j4_V0"), "VtwoVsVzero"), (("j4_V2", "Off"), "VtwoVsOff"),
                         (("j4_V0", "Off"), "VzeroVsOff")):
        for split, sname in (("iom", "Iom"), ("dev", "Dev")):
            t = T[f"{x}_vs_{y}_{split}"]
            mac(f"{name}{sname}P", pfmt(t["p_two_sided"]))
            mac(f"{name}{sname}Pone", pfmt(t["p_greater"]))
            mac(f"{name}{sname}Wins", f"{t['wins']}")
            mac(f"{name}{sname}N", f"{t['n']}")
    # budget: realised verifier cost against the grant of half a frame period
    tm = json.loads((RES / "timing_idle" / "summary.json").read_text())
    grant = 0.5 * 1000.0 / 30.0
    use = float(tm["TimeVtwoMean"]) - float(tm["TimeVzeroMean"])
    over = use / grant
    mac("BudgetGrant", f"{grant:.1f}")
    mac("BudgetUse", f"{use:.1f}")
    mac("BudgetRatio", f"{over:.2f}")

    # variants table
    desc = {"Off": "no feedback", "j4_V0": "tracker, no verifier, motion rule", "j4_V4": "tracker, no verifier, no motion rule, $T_p=\\infty$",
            "j4_V2": "tracker + verifier, verify once (frozen)", "V5": "V2, revoke after 2 empty looks$^\\ast$",
            "DONLY": "detector boxes only, no tracker$^\\ast$"}
    ids = {"Off": "Off", "j4_V0": "V0", "j4_V4": "V4", "j4_V2": "V2", "V5": "V5", "DONLY": "DO"}
    lock = ver["lockin"]
    out = ["\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{0.3\\textwidth}rrrrr@{}}", "\\toprule",
           "Id & Protection & Dev.\\ $F$ & $p$ vs V2 & IOM $F$ & $p$ vs V2 & Lock-in \\\\", "\\midrule"]
    for key in ("Off", "j4_V0", "j4_V4", "j4_V2", "V5", "DONLY"):
        if key == "j4_V2":
            pd = pi = "--"
        else:
            pd = pfmt(T[f"{key}_vs_j4_V2_dev"]["p_two_sided"]) if f"{key}_vs_j4_V2_dev" in T else \
                pfmt(T[f"j4_V2_vs_{key}_dev"]["p_two_sided"])
            pi = pfmt(T[f"{key}_vs_j4_V2_iom"]["p_two_sided"]) if f"{key}_vs_j4_V2_iom" in T else \
                pfmt(T[f"j4_V2_vs_{key}_iom"]["p_two_sided"])
        lk = {"j4_V2": "V2log", "V5": "V5", "DONLY": "DONLY"}.get(key)
        lt = f"{lock[lk]['tramstop']['share_fp_protected']:.2f}" if lk and "tramstop" in lock.get(lk, {}) else "--"
        out.append(f"{ids[key]} & {desc[key]} & {f3(S[key]['dev'])} & {pd} & {f3(S[key]['iom'])} & {pi} & {lt} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_variants.tex").write_text("\n".join(out) + "\n", encoding="utf8")

    # IOM per video: the loop settings, the post-freeze variants and the oracle
    oracle = F(cms_from_csv(cdnet_root / "runs" / "paper_oracle" / "cm.csv"))
    pv = pol["per_video_iom"]
    cols = [("Off", pv["Off"]), ("V0", pv["j4_V0"]), ("V2", pv["j4_V2"]), ("V5$^\\ast$", pv["V5"]),
            ("DO$^\\ast$", pv["DONLY"]), ("Orc.$^\\dagger$", {v: oracle[(IOM, v)] for v in IOM_VIDEOS})]
    out = ["\\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", "\\toprule",
           "Video & " + " & ".join(c for c, _ in cols) + " \\\\", "\\midrule"]
    for v in IOM_VIDEOS:
        out.append(f"{v} & " + " & ".join(f3(d[v]) for _, d in cols) + " \\\\")
    out += ["\\midrule", "Mean & " + " & ".join(f3(np.mean([d[v] for v in IOM_VIDEOS])) for _, d in cols) + " \\\\",
            "\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_iom.tex").write_text("\n".join(out) + "\n", encoding="utf8")

    # P10: verifier error rates (frozen V2), IOM videos and the development split
    v2 = ver["V2log"]
    cats = {v.name: v.category for v in cdnet.list_videos(str(cdnet_root / "dataset"), [IOM, *DEV])}

    def pooled(videos):
        nO = sum(v2["per_video"][v]["n_O"] for v in videos)
        nE = sum(v2["per_video"][v]["n_E"] for v in videos)
        mO = sum(round(v2["per_video"][v]["alpha"] * v2["per_video"][v]["n_O"]) for v in videos if v2["per_video"][v]["n_O"])
        cE = sum(round(v2["per_video"][v]["beta"] * v2["per_video"][v]["n_E"]) for v in videos if v2["per_video"][v]["n_E"])
        return nO, mO, nE, cE

    def wilson(k, n, z=1.959964):
        if n == 0:
            return float("nan"), float("nan")
        p = k / n
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return c - h, c + h

    def cell(k, n):
        if n == 0:
            return "--", "0"
        lo, hi = wilson(k, n)
        return f"{k / n:.2f} [{lo:.2f}, {hi:.2f}]", str(n)
    out = ["\\begin{tabular}{@{}lrlrl@{}}", "\\toprule",
           "Videos & Looks O & $\\alpha$ [95\\,\\% CI] & Looks E & $\\beta$ [95\\,\\% CI] \\\\", "\\midrule"]
    iom_v = [v for v in IOM_VIDEOS if v in v2["per_video"]]
    for v in iom_v:
        nO, mO, nE, cE = pooled([v])
        a_txt, nO_t = cell(mO, nO)
        b_txt, nE_t = cell(cE, nE)
        out.append(f"{v} & {nO_t} & {a_txt} & {nE_t} & {b_txt} \\\\")
    out.append("\\midrule")
    for label, vids in (("IOM (6 videos)", iom_v),
                        ("Development (25)", [v for v in v2["per_video"] if cats.get(v) in DEV])):
        nO, mO, nE, cE = pooled(vids)
        a_txt, nO_t = cell(mO, nO)
        b_txt, nE_t = cell(cE, nE)
        out.append(f"{label} & {nO_t} & {a_txt} & {nE_t} & {b_txt} \\\\")
        key = "Iom" if label.startswith("IOM") else "Dev"
        mac(f"Alpha{key}", f"{mO / nO:.2f}" if nO else "--")
        mac(f"Beta{key}", f"{cE / nE:.2f}" if nE else "--")
        mac(f"Looks{key}O", str(nO))
        mac(f"Looks{key}E", str(nE))
        lo, hi = wilson(cE, nE)
        mac(f"Beta{key}Lo", f"{lo:.2f}")
        mac(f"Beta{key}Hi", f"{hi:.2f}")
        lo, hi = wilson(mO, nO)
        mac(f"Alpha{key}Lo", f"{lo:.2f}")
        mac(f"Alpha{key}Hi", f"{hi:.2f}")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_verifier.tex").write_text("\n".join(out) + "\n", encoding="utf8")
    for c in ("O", "E"):
        lg = v2["lag1"][c]
        mac(f"LagAgree{c}", f"{lg['agreement']:.2f}" if lg["agreement"] is not None else "--")
        mac(f"LagIndep{c}", f"{lg['expected_independent']:.2f}" if lg["expected_independent"] is not None else "--")
        mac(f"LagPairs{c}", str(lg["pairs"]))
    mac("FusedE", str(v2["fused_by_class"]["E"]))
    mac("FusedO", str(v2["fused_by_class"]["O"]))
    for key, name in (("V2log", "Vtwo"), ("V5", "Vfive"), ("DONLY", "Donly")):
        t = lock.get(key, {}).get("tramstop")
        if t:
            mac(f"Tram{name}Protected", f"{100 * t['share_fp_protected']:.0f}")
            mac(f"Tram{name}Verified", f"{100 * t['share_fp_verified']:.0f}")
            mac(f"Tram{name}FP", f"{t['fp_total']:,}".replace(",", "{,}"))
    if "V2log" in lock and "V5" in lock and "tramstop" in lock["V5"]:
        mac("TramFiveOverTwo", f"{lock['V5']['tramstop']['fp_total'] / lock['V2log']['tramstop']['fp_total']:.2f}")
    if "DONLY" in lock:
        mac("DonlySweeps", f"{sum(d.get('sweeps', 0) for d in lock['DONLY'].values()):,}".replace(",", "{,}"))
    # Proposition 3, item 4, read post hoc for DONLY: k = ceil(T_rel / 9) consecutive empty sweeps
    # before a stopped object is learned; expected sweeps (a^-k - 1)/(1 - a) with independent sweeps
    a_iom = float(macros["AlphaIom"]) if macros.get("AlphaIom", "--") != "--" else None
    if a_iom is not None and 0 < a_iom < 1:
        k = math.ceil(90 / 9)
        e = (a_iom ** -k - 1) / (1 - a_iom)
        mac("DonlyK", str(k))
        mac("DonlyExpSweeps", f"{e:.0f}")
        mac("DonlyExpSec", f"{e * 9 / 30:.0f}")

    # E13: protection horizon without a verifier
    tp = pol["tp_sweep"]
    order = sorted(tp, key=lambda k: tp[k]["seconds"])
    secs = [tp[k]["seconds"] for k in order]
    for split, sname in (("dev", "Dev"), ("iom", "Iom")):
        vals = [tp[k][split] for k in order]
        best = int(np.argmax(vals))
        mac(f"Tp{sname}Best", "\\infty" if not math.isfinite(secs[best]) else f"{secs[best]:g}")
        mac(f"Tp{sname}BestF", f3(vals[best]))
        mac(f"Tp{sname}Inf", f3(vals[-1]))
        mac(f"Tp{sname}One", f3(vals[0]))
        mac(f"Tp{sname}Range", f"{max(vals) - min(vals):.3f}")
    fig, ax = plt.subplots(figsize=(style.COLUMN, 1.5))
    x = np.arange(len(order))
    ax.plot(x, [tp[k]["dev"] for k in order], "-o", color=style.ORANGE, ms=3, label="development (25 videos)")
    ax.plot(x, [tp[k]["iom"] for k in order], "-s", color=style.BLUE, ms=3, label="IOM (6 videos)")
    ax.axhline(S["j4_V2"]["iom"], color=style.BLUE, lw=0.6, ls=":")
    ax.text(len(order) - 1, S["j4_V2"]["iom"] + 0.01, "V2 (verifier), IOM", ha="right", fontsize=5.8, color=style.BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels([("$\\infty$" if not math.isfinite(s) else f"{s:g}") for s in secs])
    ax.set_xlabel("protection horizon $T_p$ (s), no verifier")
    ax.set_ylabel("F-measure")
    ax.legend(loc="lower right", fontsize=5.8)
    fig.tight_layout(pad=0.3)
    style.save(fig, FIG / "fig_horizon.pdf")

    # E11: the law on real video (no feedback, IOM)
    e = a.get("e11") or {}
    if e:
        pv11 = e["per_video"]
        mac("EelevenHbar", f"{np.mean([d['hbar'] for d in pv11.values()]):.3f}")
        mac("EelevenHbarLo", f"{min(d['hbar'] for d in pv11.values()):.3f}")
        mac("EelevenHbarHi", f"{max(d['hbar'] for d in pv11.values()):.3f}")
        mac("EelevenRank", f"{np.mean([d['rank_mean'] for d in pv11.values()]):.1f}")
        aps = [d["ap_median_s"] for d in pv11.values() if d["ap_median_s"] is not None]
        mac("EelevenApMed", f"{np.median(aps):.1f}")
        mac("EelevenUnits", f"{e['units']:,}".replace(",", "{,}"))
        mac("EelevenEarlyPct", f"{100 * e['early_loss_share']:.0f}")
        mac("EelevenBelow", f"{e['below_kdet']:,}".replace(",", "{,}"))
        bins = e["bins_s"]
        P = e["pooled"]
        rec = [d / n if n else float("nan") for d, n in zip(P["detected"], P["n"])]
        prd = [p / n if n else float("nan") for p, n in zip(P["predicted"], P["n"])]
        for j, lo in enumerate(bins[:-1]):
            tag = {1.0: "One", 3.0: "Three", 5.0: "Five", 10.0: "Ten", 30.0: "Thirty", 60.0: "Sixty"}[lo]
            mac(f"Eeleven{tag}Meas", f"{rec[j]:.2f}" if math.isfinite(rec[j]) else "--")
            mac(f"Eeleven{tag}Pred", f"{prd[j]:.2f}" if math.isfinite(prd[j]) else "--")
        # residual recall beyond 5 s (bins starting at 5 s or later)
        tail = [rec[j] for j, lo in enumerate(bins[:-1]) if lo >= 5.0 and math.isfinite(rec[j])]
        mac("EelevenTailLo", f"{min(tail):.2f}")
        mac("EelevenTailHi", f"{max(tail):.2f}")
    return a


def events() -> None:
    """J11 §3.6: event-level retention with a cluster bootstrap (experiments/j11_events.py)."""
    s = json.loads((RES / "j11_events" / "summary.json").read_text())
    names = {"paper_off": "Off", "j4_V0": "Vzero", "j4_V2": "Vtwo", "j11_DONLY": "Donly", "j11_V5": "Vfive"}
    mac("EventsN", str(s["events"]))
    mac("EventsSofa", str(s["events_per_video"].get("sofa", 0)))
    for tag, name in names.items():
        if tag in s["event_recall"]:
            r = s["event_recall"][tag]
            mac(f"Ev{name}", f"{r['mean']:.2f}")
            mac(f"Ev{name}Lo", f"{r['ci95'][0]:.2f}")
            mac(f"Ev{name}Hi", f"{r['ci95'][1]:.2f}")
    for a_, b_ in (("j4_V2", "j4_V0"), ("j4_V2", "paper_off"), ("j4_V2", "j11_DONLY"), ("j4_V2", "j11_V5")):
        key, sign = (f"{a_}-{b_}", 1) if f"{a_}-{b_}" in s["differences"] else (f"{b_}-{a_}", -1)
        if key not in s["differences"]:
            continue
        d = s["differences"][key]
        lo, hi = sorted((sign * d["ci"][0], sign * d["ci"][1]))
        nm = f"EvDiff{names[a_]}{names[b_]}"
        mac(nm, sdiff(sign * d["point"]))
        mac(nm + "Lo", sdiff(lo))
        mac(nm + "Hi", sdiff(hi))
    q = s["stop_duration_s_quantiles"]
    for k, name in (("50", "Med"), ("75", "Qthree"), ("90", "Pninety")):
        mac(f"StopDur{name}", f"{q[k]:.1f}")


def e14(cdnet_root: pathlib.Path) -> None:
    """E14 (J11 §3.9): baselines with our post-processing and our grid budget."""
    out = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
           " & \\multicolumn{2}{c}{Authors' rule, 20k} & \\multicolumn{2}{c}{+ majority, 20k} & "
           "\\multicolumn{2}{c}{+ majority, 80k} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
           "Method & Dev. & IOM & Dev. & IOM & Dev. & IOM \\\\", "\\midrule"]
    sel = json.loads((RES / "e14" / "selection.json").read_text()) if (RES / "e14" / "selection.json").exists() else {}
    for label, key in BASELINES:
        raw = F(cms_from_csv(cdnet_root / "baselines" / f"{key}_native" / "cm.csv"))
        cells = [f3(np.mean([cat_mean(raw, c) for c in DEV])), f3(cat_mean(raw, IOM))]
        p20 = RES / "e14" / f"post20k_{key}" / "post_cm.csv"
        if p20.exists():
            f20 = F(cms_from_csv(p20))
            cells += [f3(np.mean([cat_mean(f20, c) for c in DEV])), f3(cat_mean(f20, IOM))]
            mac(f"Eq{key.capitalize()}TwentyDev", cells[2])
            mac(f"Eq{key.capitalize()}TwentyIOM", cells[3])
        else:
            cells += ["--", "--"]
        p80 = RES / "e14" / f"post80k_{key}" / "post_cm.csv"
        if p80.exists():
            f80 = F(cms_from_csv(p80))
            cells += [f3(np.mean([cat_mean(f80, c) for c in DEV])), f3(cat_mean(f80, IOM))]
            mac(f"Eq{key.capitalize()}EightyDev", cells[4])
            mac(f"Eq{key.capitalize()}EightyIOM", cells[5])
        else:
            cells += ["--", "--"]
        # the sparsity weights differ between the 20k and 80k columns; they are given in the text
        out.append(f"{label} & " + " & ".join(cells) + " \\\\")
    out += ["\\midrule",
            f"V2, verified loop (ours) & -- & -- & -- & -- & {macros['VtwoDev']} & {macros['VtwoIOM']} \\\\",
            f"DO, detector only (ours) & -- & -- & -- & -- & {macros['DonlyDev']} & {macros['DonlyIOM']} \\\\",
            "\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_e14.tex").write_text("\n".join(out) + "\n", encoding="utf8")
    for key in ("orpca", "incpcp"):
        d = sel.get(key)
        if isinstance(d, dict) and d.get("selected") is not None:
            mac(f"Eq{key.capitalize()}Lambda", f"{d['selected']:g}")
            mac(f"Eq{key.capitalize()}LambdaDevF", f3(d["dev_F_post"][f"{d['selected']:g}"]))


J12 = RES / "j12"
CLEAN_OURS = (("OFFlog", "Off"), ("V0", "Vzero"), ("V2log", "Vtwo"), ("DONLY", "Donly"), ("V5", "Vfive"))


def pfmt_exact(p: float) -> str:
    """Exact Wilcoxon p-values as in S1: three significant digits, < 0.001 below."""
    return "<0.001" if p < 0.001 else f"{p:.3g}"


def fig_lasiesta(series: pathlib.Path, best: str | None) -> None:
    """E15: recall of the static-object pixels through the two long LASIESTA stops (both languages)."""
    rows = list(csv.DictReader(open(series)))
    sem = RES / "e19" / "lasiesta" / "static_series.csv"
    if sem.exists():
        rows += [r for r in csv.DictReader(open(sem)) if r["method"] == "SEM"]
    lines = [("OFFlog", style.GREY, ":", {"en": "no feedback", "tr": "korumasız"}),
             ("V0", style.ORANGE, "--", {"en": "V0", "tr": "takip"}),
             ("V2log", style.BLUE, "-", {"en": "V2", "tr": "doğrulamalı takip"}),
             ("DONLY", style.INK, "-", {"en": "DO", "tr": "tespit"})]
    if best:
        lab = dict((k, lb) for lb, k in BASELINES)[best]
        lines.append((f"{best}_eq", style.AQUA, "-.", {"en": lab, "tr": lab}))
    lines.append(("SEM", "#8a4fc4", (0, (4, 1.2)), {"en": "SemanticBGS", "tr": "SemanticBGS"}))
    panels = (("I_CA_02", {"en": "I_CA_02: a person stands", "tr": "duran kişi"}),
              ("I_MB_01", {"en": "I_MB_01: an abandoned bag", "tr": "bırakılan çanta"}))
    for lang in ("en", "tr"):
        fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 1.45 if lang == "en" else 1.25), sharey=True)
        for ax, (vid, title) in zip(axes, panels):
            for key, color, ls, lab in lines:
                pts = [(int(r["frames_since_start"]), int(r["hit"]) / int(r["static_px"])) for r in rows
                       if r["method"] == key and r["video"] == vid and int(r["static_px"]) > 0]
                if pts:
                    x, y = zip(*sorted(pts))
                    ax.plot(np.array(x) / 30.0, y, linestyle=ls, color=color, lw=0.9, label=lab[lang])
            ax.set_title(title[lang], fontsize=6.8)
            ax.set_xlabel("time since the stop (s)" if lang == "en" else "duruştan sonraki süre (s)")
            ax.set_ylim(-0.02, 1.02)
        axes[0].set_ylabel("recall of stopped pixels" if lang == "en" else "duyarlılık")
        if lang == "en":
            fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=6, fontsize=5.4, handlelength=1.5,
                       columnspacing=0.8, handletextpad=0.3, borderaxespad=0.0)
            fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.93))
        else:
            fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=6, fontsize=5.4, handlelength=1.5,
                       columnspacing=0.6, handletextpad=0.3, borderaxespad=0.0)
            fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.93))
        style.save(fig, FIG / ("fig_lasiesta.pdf" if lang == "en" else "fig_lasiesta_tr.pdf"))


SBM_CATS = (("IntermittentMotion", "IM"), ("Bootstrapping", "Boot."), ("ColorCamouflage", "Col.\\ cam."),
            ("DepthCamouflage", "Dep.\\ cam."), ("IlluminationChanges", "Illum."), ("OutOfRange", "Out of r."),
            ("Shadows", "Shadows"))


SBM_SEC = tuple(c for c, _ in SBM_CATS if c != "IntermittentMotion")
SBM_COMMON = tuple(c for c in SBM_SEC if c != "Bootstrapping")


def sbm_mean(per_category: dict, cats) -> float:
    return float(np.mean([per_category[c] for c in cats]))


def sbm_table(sbm: dict) -> None:
    """E16: F-measure per SBM-RGBD category, every method; mean over the five secondary categories all run on."""
    out = ["\\begin{tabular}{@{}l" + "r" * (len(SBM_CATS) + 1) + "@{}}", "\\toprule",
           "Method & " + " & ".join(lab for _, lab in SBM_CATS) + " & Mean$^\\ast$ \\\\", "\\midrule"]

    def row(label: str, key: str) -> str:
        cells = []
        for cat, _ in SBM_CATS:
            v = sbm["F_per_category"][key][cat]
            cells.append("--" if v is None else f3(v))
        return " & ".join([label, *cells, f3(sbm_mean(sbm["F_per_category"][key], SBM_COMMON))]) + " \\\\"
    for key, label in (("OFFlog", "No feedback"), ("V0", "V0"), ("V2log", "V2"), ("DONLY", "DO")):
        out.append(row(label, key))
    for s_, mark in (("auth", "$^\\ddagger$"), ("eq", "$^\\dagger$")):
        out.append("\\midrule")
        for label, b in BASELINES:
            out.append(row(label + mark, f"{b}_{s_}"))
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_sbm.tex").write_text("\n".join(out) + "\n", encoding="utf8")


def fig_sbm_exposure(e: dict) -> None:
    """E16 diagnostic (post hoc): background grey level and false positives through Shelves."""
    roi = min(int(k) for k in e["fp_per_labelled_frame"]["OFFlog"])
    fig, axes = plt.subplots(2, 1, figsize=(style.COLUMN, 2.3), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.25]})
    g = sorted((int(k), v) for k, v in e["grey"].items())
    axes[0].plot([x for x, _ in g], [y for _, y in g], "-", color=style.INK, lw=0.8)
    axes[0].set_ylabel("background\ngrey level")
    for key, color, ls, lab in (("OFFlog", style.GREY, ":", "no feedback"), ("V2log", style.BLUE, "-", "V2"),
                                ("DONLY", style.INK, "-", "DO")):
        pts = sorted((int(k), v) for k, v in e["fp_per_labelled_frame"][key].items())
        axes[1].plot([x for x, _ in pts], [max(y, 1) for _, y in pts], ls, color=color, lw=0.9, label=lab)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("false positives\nper labelled frame")
    axes[1].set_xlabel("frame")
    axes[1].legend(loc="upper left", fontsize=5.6, handlelength=1.8, labelspacing=0.25)
    for ax in axes:
        ax.axvline(roi, color=style.GREY, lw=0.5, ls="--")
    fig.tight_layout(pad=0.3, h_pad=0.4)
    style.save(fig, FIG / "fig_sbm_exposure.pdf")


TAU_LABELS = (("slow", "slow", "yavaş"), ("100", "100", "100"), ("10", "10", "10"), ("0", "0", "0"))
DYN_PRED = (("vector", style.INK, "o", "full recursion", "$a_{t,s}$"), ("const_r", style.ORANGE, "s", "$r(1-f)$", "$r(1-f)$"),
            ("const_1", style.AQUA, "^", "$1-f$", "$1-f$"))


def e17_rows() -> list[dict]:
    """E17: runs without a rank crossing before absorption, at least two counted components at the onset."""
    rows = list(csv.DictReader(open(RES / "e17" / "raw.csv")))
    for r in rows:
        for k, v in r.items():
            if k not in ("op", "tau"):
                r[k] = float(v)
    return [r for r in rows if r["measured"] >= 0 and not 0 <= r["measured_cross"] <= r["measured"] + 1]


def e17_ratio(rows, key) -> np.ndarray:
    return np.array([max(r[key] - r["release"], 1) / max(r["measured"] - r["release"], 1) for r in rows])


def dynamics_panel(ax, lang: str) -> None:
    """Predicted over measured absorption time against the correlation time of the scores (median, quartiles)."""
    rows = [r for r in e17_rows() if r["onset_rank"] >= 2]
    ax.axhspan(0.5, 2, color=style.GRID, lw=0, zorder=0)
    ax.axhline(1, color=style.INK, lw=0.6)
    for j, (key, color, marker, en, tr) in enumerate(DYN_PRED):
        x = np.arange(len(TAU_LABELS)) + 0.22 * (j - 1)
        q = np.array([np.percentile(e17_ratio([r for r in rows if r["tau"] == tau], key), (25, 50, 75))
                      for tau, _, _ in TAU_LABELS])
        ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt=marker, color=color, ms=3, lw=0.8,
                    mec="white", mew=0.3, label=en if lang == "en" else tr, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.2, 14)
    ax.set_yticks([0.25, 0.5, 1, 2, 4])
    ax.set_yticklabels(["1/4", "1/2", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xticks(range(len(TAU_LABELS)))
    ax.set_xticklabels([t[1 if lang == "en" else 2] for t in TAU_LABELS])


def fig_dynamics() -> None:
    fig, ax = plt.subplots(figsize=(style.COLUMN, 1.5))
    dynamics_panel(ax, "en")
    ax.set_xlabel("correlation time of the scores (frames)")
    ax.set_ylabel("predicted / measured")
    ax.legend(loc="upper right", ncols=3, fontsize=6, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    style.save(fig, FIG / "fig_dynamics.pdf")


def j13() -> None:
    """J13: score dynamics (E17), real video (E18, E21, E22), OR-PCA's gain (E20), semantic baseline (E19)."""
    a = json.loads((RES / "e17" / "analysis.json").read_text())
    rows = e17_rows()
    two = [r for r in rows if r["onset_rank"] >= 2]
    mac("DynRuns", f"{a['runs']:,}".replace(",", "{,}"))
    mac("DynScored", f"{len(rows):,}".replace(",", "{,}"))
    mac("DynTwo", f"{len(two):,}".replace(",", "{,}"))

    def within(sel, key):
        q = e17_ratio(sel, key)
        return 100 * float(np.mean((q <= 2) & (q >= 0.5)))
    for tau, name in (("slow", "Slow"), ("100", "Hundred"), ("10", "Ten"), ("0", "Indep")):
        mac(f"DynVec{name}Pct", f"{within([r for r in rows if r['tau'] == tau], 'vector'):.0f}")
        sel = [r for r in two if r["tau"] == tau]
        for key, tag in (("vector", "Vec"), ("scalar", "Lev"), ("const_r", "RankGain"), ("const_1", "OneGain")):
            mac(f"Dyn{tag}{name}Ratio", f"{np.median(e17_ratio(sel, key)):.2f}")
            if key != "vector":
                mac(f"Dyn{tag}{name}Pct", f"{within(sel, key):.0f}")
    lo = [r for r in csv.DictReader(open(RES / "e01" / "raw.csv")) if float(r["contrast"]) < 10]
    q = np.array([max(float(r["pred"]) - float(r["release"]), 1) / max(float(r["measured"]) - float(r["release"]), 1) for r in lo])
    mac("EoneLowN", f"{len(lo):,}".replace(",", "{,}"))
    mac("EoneLowWithinTwoPct", f"{100 * np.mean((q <= 2) & (q >= 0.5)):.0f}")

    e18 = json.loads((RES / "e18" / "analysis.json").read_text())
    e21 = json.loads((RES / "e21" / "analysis.json").read_text())
    from scipy.stats import spearmanr
    for tag, name in (("iom", "Iom"), ("las", "Las")):
        d = e18[tag]
        mac(f"Real{name}Units", f"{d['units']:,}".replace(",", "{,}"))
        mac(f"Real{name}Intact", f"{d['intact_units']:,}".replace(",", "{,}"))
        mac(f"Real{name}IntactPct", f"{100 * d['intact_units'] / d['units']:.1f}" if d["intact_units"] / d["units"] < 0.1
            else f"{100 * d['intact_units'] / d['units']:.0f}")
        mac(f"Real{name}AllVec", f"{d['all']['vector'][1]:.2f}")
        mac(f"Real{name}IntactMeas", f"{d['intact']['detected'][1]:.2f}")
        mac(f"Real{name}IntactVec", f"{d['intact']['vector'][1]:.2f}")
        c = e21[tag]
        for k, cname in enumerate(("Released", "Threshold", "Filter", "Fit")):
            mac(f"Early{name}{cname}Pct", f"{100 * c['share'][k]:.0f}")
        scr = sum(v for k, v in c["causes"].items() if k != "clock")
        mac(f"Early{name}ScreenPct", f"{100 * scr / sum(c['causes'].values()):.0f}")
        r = e21[f"e22_{tag}"]
        z = np.load(RES / "e21" / f"e22_{tag}.npz")["d"]
        mac(f"Learn{name}Units", f"{r['units']:,}".replace(",", "{,}"))
        mac(f"Learn{name}Meas", f"{r['measured_median']:.0f}")
        mac(f"Learn{name}Vec", f"{r['vector']['median']:.0f}")
        mac(f"Learn{name}VecRatio", f"{r['vector']['median_ratio']:.2f}")
        mac(f"Learn{name}Scal", f"{r['scalar']['median']:.0f}")
        mac(f"Learn{name}ScalRatio", f"{r['scalar']['median_ratio']:.1f}")
        mac(f"Learn{name}VecPct", f"{100 * r['vector']['within_x2']:.0f}")
        mac(f"Learn{name}ScalPct", f"{100 * r['scalar']['within_x2']:.0f}")
        k3 = 4.0 / (z[:, 1] + 1)
        mac(f"Learn{name}ThreePct", f"{100 * np.mean((k3 <= 2) & (k3 >= 0.5)):.0f}")
        mac(f"Learn{name}VecRho", f"{spearmanr(z[:, 1], z[:, 2])[0]:.2f}")
        mac(f"Learn{name}ScalRho", f"{spearmanr(z[:, 1], z[:, 3])[0]:.2f}")
    b = list(csv.DictReader(open(RES / "e20" / "raw.csv")))
    mac("OrpcaVecFactor", f"{np.median([float(r['vector']) / float(r['measured']) for r in b]):.2f}")


def fig_law() -> None:
    """The law on synthetic scenes: predicted and measured absorption times (E1) and the effect of the scores' speed (E17)."""
    rows = list(csv.DictReader(open(RES / "e01" / "raw.csv")))
    for r in rows:
        for k, v in r.items():
            if k != "op":
                r[k] = float(v)
    absorbed = [r for r in rows if r["contrast"] >= 10 and r["measured"] >= 0]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(style.COLUMN, 1.3), gridspec_kw={"width_ratios": [1, 1.25]})
    for op, color, marker, lab in (("soft", style.BLUE, "o", "sınırlı"), ("release", style.GREY, "s", "gecikmeli")):
        sel = [r for r in absorbed if r["op"] == op]
        m = np.array([r["measured"] - r["release"] + 1 for r in sel])
        p = np.array([r["pred"] - r["release"] + 1 for r in sel])
        ok = np.isfinite(p) & (p > 0)
        ax.scatter(p[ok], m[ok], s=2.5, alpha=0.35, color=color, marker=marker, linewidths=0, label=lab)
    g = np.array([0.5, 4000])
    ax.plot(g, g, color=style.INK, lw=0.6)
    ax.fill_between(g, g / 2, g * 2, color=style.GRID, zorder=0, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 3000)
    ax.set_ylim(0.8, 1500)
    ax.set_xlabel("öngörülen süre (kare)")
    ax.set_ylabel("ölçülen süre (kare)")
    leg = ax.legend(loc="upper left", handletextpad=0.2, markerscale=3, borderaxespad=0.1, fontsize=5.8)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    dynamics_panel(bx, "tr")
    bx.set_xlabel("ilinti süresi (kare)")
    bx.set_ylabel("öngörülen / ölçülen")
    bx.legend(loc="upper right", ncols=3, fontsize=5.4, handletextpad=0.05, columnspacing=0.5, borderaxespad=0.0)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    style.save(fig, FIG / "fig_law_tr.pdf")


def e19() -> None:
    """E19: SemanticBGS on the masks of the model without feedback (thresholds selected on the development videos)."""
    root = RES / "e19"
    if not (root / "sbm_im" / "analysis.json").exists():
        return
    sel = json.loads((root / "selection.json").read_text())
    mac("SemDev", f3(sel["selected_F"]))
    mac("SemDefDev", f3(sel["default_F"]))
    mac("SemTauBg", f"{sel['selected'][0]:g}")
    mac("SemTauFg", f"{sel['selected'][1]:g}")
    rows = list(csv.DictReader(open(root / "test.csv")))
    las = json.loads((root / "lasiesta" / "analysis.json").read_text())
    sbm = json.loads((root / "sbm_im" / "analysis.json").read_text())
    mac("LasPrecDonly", f"{las['P_mean']['DONLY']:.2f}")
    for key, pair, n in (("SEM", "selected", "Sem"), ("SEMdef", "default", "SemDef")):
        mac(f"{n}IOM", f3(float(np.mean([float(r["F"]) for r in rows if r["set"] == "iom" and r["pair"] == pair]))))
        mac(f"LasF{n}", f3(las["F_mean"][key]))
        mac(f"LasSt{n}", f"{las['static_recall'][key]['pooled']['all']:.2f}")
        mac(f"LasEv{n}", f"{las['events']['recall'][key]:.2f}")
        mac(f"LasPrec{n}", f"{las['P_mean'][key]:.2f}")
        for seq, where in (("I_MB_01#2", "Mb"), ("I_CA_02#1", "CaTwo"), ("I_CA_01#1", "CaOne")):
            mac(f"LasSt{n}{where}", f"{las['static_recall'][key]['per_period'][seq]['all']:.2f}")
        mac(f"SbmIm{n}", f3(sbm["F_mean"][key]))
        mac(f"SbmImRec{n}", f"{sbm['R_mean'][key]:.2f}")
        for tag, a in (("Las", las), ("SbmIm", sbm)):
            t = a["paired_tests"][f"DONLY_vs_{key}"]
            mac(f"{tag}DonlyVs{n}P", pfmt_exact(t["p_two_sided"]))
            mac(f"{tag}DonlyVs{n}Wins", str(t["wins"]))


def j12() -> None:
    """J12: NORST operator-form check, E15 (LASIESTA) and E16 (SBM-RGBD); tables of the clean tests."""
    eq = J12 / "norst_equiv.json"
    if eq.exists():
        e = json.loads(eq.read_text())
        mac("NorstEquivFrames", f"{sum(v['frames'] for v in e['videos'].values()):,}".replace(",", "{,}"))
        mac("NorstEquivDiff", f"{e['disagree_pct']:.3g}")
    la = J12 / "lasiesta" / "analysis.json"
    if not la.exists():
        return
    a = json.loads(la.read_text())
    Fm, st, ev = a["F_mean"], a["static_recall"], a.get("events", {}).get("recall", {})
    for key, name in CLEAN_OURS:
        if key in Fm:
            mac(f"LasF{name}", f3(Fm[key]))
            mac(f"LasSt{name}", f"{st[key]['pooled']['all']:.2f}")
            mac(f"LasStLast{name}", f"{st[key]['pooled']['last_third']:.2f}")
            if key in ev:
                mac(f"LasEv{name}", f"{ev[key]:.2f}")
    for _, b in BASELINES:
        for s, tag in (("auth", "Auth"), ("eq", "Eq")):
            k = f"{b}_{s}"
            if k in Fm:
                mac(f"LasF{b.capitalize()}{tag}", f3(Fm[k]))
                if k in st:
                    mac(f"LasSt{b.capitalize()}{tag}", f"{st[k]['pooled']['all']:.2f}")
                if k in ev:
                    mac(f"LasEv{b.capitalize()}{tag}", f"{ev[k]:.2f}")
    t = a["paired_tests"]
    for pair, name in (("DONLY_vs_V2log", "DonlyVsVtwo"), ("V2log_vs_OFFlog", "VtwoVsOff"),
                       ("DONLY_vs_OFFlog", "DonlyVsOff"), ("V0_vs_OFFlog", "VzeroVsOff"),
                       ("V2log_vs_V0", "VtwoVsVzero")):
        if pair in t and "p_two_sided" in t[pair]:
            mac(f"Las{name}P", pfmt_exact(t[pair]["p_two_sided"]))
            mac(f"Las{name}Wins", str(t[pair]["wins"]))
            mac(f"Las{name}Diff", f"{t[pair]['mean_diff']:+.3f}")
    best = None
    for _, b in BASELINES:
        k = f"DONLY_vs_{b}_eq"
        if k in t and "p_two_sided" in t[k]:
            if best is None or Fm[f"{b}_eq"] > Fm[f"{best}_eq"]:
                best = b
    if best is not None:
        mac("LasBestBase", dict((k, lab) for lab, k in BASELINES)[best])
        mac("LasBestBaseF", f3(Fm[f"{best}_eq"]))
        mac("LasDonlyVsBestP", pfmt_exact(t[f"DONLY_vs_{best}_eq"]["p_two_sided"]))
        mac("LasDonlyVsBestWins", str(t[f"DONLY_vs_{best}_eq"]["wins"]))
    for _, b in BASELINES:
        for s, tag in (("auth", "Auth"), ("eq", "Eq")):
            k = f"DONLY_vs_{b}_{s}"
            if k in t and "p_two_sided" in t[k]:
                mac(f"LasDonlyVs{b.capitalize()}{tag}P", pfmt_exact(t[k]["p_two_sided"]))
                mac(f"LasDonlyVs{b.capitalize()}{tag}Wins", str(t[k]["wins"]))
    same = all(abs(Fm.get("V5", -1) - Fm.get("V2log", -2)) < 1e-12 for _ in [0])
    mac("LasVfiveSame", "1" if same else "0")
    if "events" in a:
        mac("LasEventsN", str(a["events"]["n"]))
    fpl = J12 / "lasiesta" / "fp_location.json"
    if fpl.exists():
        fs_ = json.loads(fpl.read_text())["summary"]
        mac("LasFprOff", f"{100 * fs_['OFFlog']['fpr']:.1f}")
        mac("LasFprDonly", f"{100 * fs_['DONLY']['fpr']:.1f}")
        mac("LasFprOrpca", f"{100 * fs_['orpca_eq']['fpr']:.2f}")
        mac("LasFpFarPct", f"{100 * fs_['OFFlog']['far_share']:.0f}")
    ret = max((b for _, b in BASELINES if f"{b}_eq" in st), key=lambda b: st[f"{b}_eq"]["pooled"]["all"], default=None)
    if ret is not None:
        mac("LasBestRetBase", dict((k, lb) for lb, k in BASELINES)[ret])
    if (J12 / "lasiesta" / "static_series.csv").exists():
        fig_lasiesta(J12 / "lasiesta" / "static_series.csv", ret)
    e11 = a.get("e11")
    if e11:
        mac("LasEoneMeas", f"{e11['measured'][0]:.2f}")
        mac("LasEonePred", f"{e11['predicted'][0]:.2f}")
        mac("LasEthreeMeas", f"{e11['measured'][1]:.2f}")
        mac("LasEthreePred", f"{e11['predicted'][1]:.2f}")
        mac("LasEelevenUnits", f"{e11['units']:,}".replace(",", "{,}"))
    per = st.get("V2log", {}).get("per_period", {})
    for seq, name in (("I_CA_01#1", "CaOne"), ("I_CA_02#1", "CaTwo"), ("I_MB_01#2", "Mb")):
        for key, m in (("OFFlog", "Off"), ("V0", "Vzero"), ("V2log", "Vtwo"), ("DONLY", "Donly")):
            if key in st and seq in st[key]["per_period"]:
                mac(f"LasSt{m}{name}", f"{st[key]['per_period'][seq]['all']:.2f}")
    for key, m in (("V0", "Vzero"), ("V2log", "Vtwo")):
        for seq, name in (("I_CA_02#1", "CaTwo"), ("I_MB_01#2", "Mb")):
            diff = st[key]["per_period"][seq]["all"] - st["OFFlog"]["per_period"][seq]["all"]
            mac(f"LasGain{m}{name}", f"{diff:.3f}")
    for seq, name in (("I_CA_02", "Ca"), ("I_MB_01", "Mb")):
        lk = J12 / "lasiesta" / "lockin" / f"V2log_{seq}.json"
        if lk.exists():
            d = json.loads(lk.read_text())
            mac(f"LasCovVtwo{name}", f"{100 * d['old_cov_verified'] / d['old_fg']:.0f}")
    # SBM-RGBD (E16), when run
    sb = J12 / "sbmrgbd" / "analysis.json"
    sbm = json.loads(sb.read_text()) if sb.exists() else None
    if sbm and "common" in sbm and not sbm.get("incomplete"):
        # E16 secondary endpoint (amendment 2): mean F over categories. Comparisons over the five secondary
        # categories every method runs on (no Bootstrapping for NORST and incPCP); ours also over all six.
        pc = sbm["F_per_category"]
        for key, name in CLEAN_OURS:
            mac(f"SbmF{name}", f3(sbm_mean(pc[key], SBM_SEC)))
            mac(f"SbmFc{name}", f3(sbm_mean(pc[key], SBM_COMMON)))
            mac(f"SbmBoot{name}", f3(pc[key]["Bootstrapping"]))
        for _, b in BASELINES:
            for s_, tag in (("eq", "Eq"), ("auth", "Auth")):
                mac(f"SbmFc{b.capitalize()}{tag}", f3(sbm_mean(pc[f"{b}_{s_}"], SBM_COMMON)))
        for b in ("grasta", "orpca"):
            mac(f"SbmBoot{b.capitalize()}Eq", f3(pc[f"{b}_eq"]["Bootstrapping"]))
        with open(J12 / "sbmrgbd" / "per_video.csv") as fh:
            nsec = [r["category"] for r in csv.DictReader(fh)]
        mac("SbmVideos", str(sbm["videos"]))
        mac("SbmCats", str(len(sbm["categories"])))
        mac("SbmSecVideos", str(sum(c in SBM_SEC for c in nsec)))
        mac("SbmFcVideos", str(sum(c in SBM_COMMON for c in nsec)))
        sbm_table(sbm)
    # E16 primary endpoints: IntermittentMotion only (tests over its six videos)
    si = J12 / "sbmrgbd_im" / "analysis.json"
    if si.exists():
        ai = json.loads(si.read_text())
        t = ai["paired_tests"]
        for pair, name in (("DONLY_vs_V2log", "DonlyVsVtwo"), ("V2log_vs_OFFlog", "VtwoVsOff"),
                           ("DONLY_vs_OFFlog", "DonlyVsOff")):
            if pair in t and t[pair].get("p_two_sided") is not None:
                mac(f"SbmIm{name}P", pfmt_exact(t[pair]["p_two_sided"]))
                mac(f"SbmIm{name}Wins", str(t[pair]["wins"]))
        for key, name in CLEAN_OURS:
            if key in ai["F_mean"]:
                mac(f"SbmIm{name}", f3(ai["F_mean"][key]))
        for _, b in BASELINES:
            if f"{b}_eq" in ai["F_mean"]:
                mac(f"SbmIm{b.capitalize()}Eq", f3(ai["F_mean"][f"{b}_eq"]))
                mac(f"SbmIm{b.capitalize()}Auth", f3(ai["F_mean"][f"{b}_auth"]))
        if "R_mean" in ai:                     # endpoint (1): recall and precision alongside F
            for key, name in CLEAN_OURS + tuple((f"{b}_eq", f"{b.capitalize()}Eq") for _, b in BASELINES):
                mac(f"SbmImRec{name}", f"{ai['R_mean'][key]:.2f}")
                mac(f"SbmImPrec{name}", f"{ai['P_mean'][key]:.2f}")
        for pair, name in (("DONLY_vs_norst_eq", "DonlyVsNorstEq"), ("DONLY_vs_incpcp_eq", "DonlyVsIncpcpEq"),
                           ("DONLY_vs_orpca_eq", "DonlyVsOrpcaEq"), ("DONLY_vs_grasta_eq", "DonlyVsGrastaEq")):
            if pair in t and t[pair].get("p_two_sided") is not None:
                mac(f"SbmIm{name}P", pfmt_exact(t[pair]["p_two_sided"]))
                mac(f"SbmIm{name}Wins", str(t[pair]["wins"]))
        pv = {r["video"]: r for r in csv.DictReader(open(J12 / "sbmrgbd_im" / "per_video.csv"))}
        for vid, tag in (("Shelves", "Shelves"), ("abandoned2", "AbandonedTwo"), ("movedBackground1", "MovedOne"),
                         ("movedBackground2", "MovedTwo")):
            for key, name in (("OFFlog", "Off"), ("V2log", "Vtwo"), ("DONLY", "Donly")):
                mac(f"Sbm{tag}{name}", f"{float(pv[vid][key]):.3f}")
        for key, name in (("OFFlog", "Off"), ("V2log", "Vtwo"), ("DONLY", "Donly")):     # post hoc, with the diagnostic
            mac(f"SbmImRest{name}", f3(float(np.mean([float(r[key]) for v, r in pv.items() if v != "Shelves"]))))
    ex = J12 / "sbmrgbd" / "exposure_shelves.json"
    if ex.exists():
        e = json.loads(ex.read_text())["summary"]
        mac("SbmExpMed", f"{e['grey_before_roi_median']:.0f}")
        mac("SbmExpMin", f"{e['grey_min']:.0f}")
        mac("SbmExpMax", f"{e['grey_max']:.0f}")
        mac("SbmShelvesFpOff", f"{e['fp_total']['OFFlog']:,}".replace(",", "{,}"))
        mac("SbmShelvesFpDonly", f"{e['fp_total']['DONLY']:,}".replace(",", "{,}"))
        mac("SbmShelvesFpVtwo", f"{e['fp_total']['V2log']:,}".replace(",", "{,}"))
        fig_sbm_exposure(json.loads(ex.read_text()))

    # the table of the clean tests, with English and with Turkish labels
    def cell(name: str) -> str:
        return macros.get(name, "--")
    rows = [("Korumasız", "No feedback", "Off", "Off", "Off"),
            ("Takip", "V0 (tracker)", "Vzero", "Vzero", "Vzero"),
            ("Doğrulamalı takip", "V2 (tracker + verifier)", "Vtwo", "Vtwo", "Vtwo"),
            ("Tespit", "DO (detector only)", "Donly", "Donly", "Donly")]
    sbm_cols = "SbmImOff" in macros
    for lang in ("tr", "en"):
        h = (("Yöntem", "IOM", "Gel.", "F", "Duran", "Olay", "F", "Duy.") if lang == "tr"
             else ("Method", "IOM", "Dev.", "F", "Stopped", "Events", "F", "Rec."))
        ncol = 6 + 2 * int(sbm_cols)
        out = ["\\begin{tabular}{@{}l" + "r" * (ncol - 1) + "@{}}", "\\toprule",
               " & \\multicolumn{2}{c}{CDnet F} & \\multicolumn{3}{c}{LASIESTA}"
               + (" & \\multicolumn{2}{c@{}}{SBM-RGBD}" if sbm_cols else "") + " \\\\",
               "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}" + ("\\cmidrule(l){7-8}" if sbm_cols else ""),
               " & ".join(h[:ncol]) + " \\\\", "\\midrule"]
        cd = {"Off": ("OffIOM", "OffDev"), "Vzero": ("VzeroIOM", "VzeroDev"), "Vtwo": ("VtwoIOM", "VtwoDev"),
              "Donly": ("DonlyIOM", "DonlyDev")}
        body: list[list[str]] = []
        if "SemIOM" in macros:
            body.append(["SemanticBGS$^\\ddagger$", *map(cell, ("SemIOM", "SemDev", "LasFSem", "LasStSem", "LasEvSem", "SbmImSem", "SbmImRecSem"))])
        top = len(body) + len(rows)
        for tr, en, k, _, _ in rows:
            line = [tr if lang == "tr" else en, cell(cd[k][0]), cell(cd[k][1]), cell(f"LasF{k}"), cell(f"LasSt{k}"),
                    cell(f"LasEv{k}")]
            if sbm_cols:
                line += [cell(f"SbmIm{k}"), cell(f"SbmImRec{k}")]
            body.append(line)
        
        for label, b in BASELINES:
            B = b.capitalize()
            line = [label + "$^\\dagger$", cell(f"Eq{B}EightyIOM"), cell(f"Eq{B}EightyDev"), cell(f"LasF{B}Eq"),
                    cell(f"LasSt{B}Eq"), cell(f"LasEv{B}Eq")]
            if sbm_cols:
                line += [cell(f"SbmIm{B}Eq"), cell(f"SbmImRec{B}Eq")]
            body.append(line)
        for c in range(1, ncol):                                            # the best value of each column in bold
            best = max(float(r[c]) for r in body if r[c] != "--")
            for r in body:
                if r[c] != "--" and float(r[c]) == best:
                    r[c] = f"\\textbf{{{r[c]}}}"
        lines = [" & ".join(r) + " \\\\" for r in body]
        out += lines[:top] + ["\\midrule"] + lines[top:] + ["\\bottomrule", "\\end{tabular}"]
        (GEN / ("tab_clean_tr.tex" if lang == "tr" else "tab_clean.tex")).write_text("\n".join(out) + "\n",
                                                                                  encoding="utf8")


def write_macros() -> None:
    lines = ["% Generated by paper/scripts/make_artifacts.py — do not edit."]
    for k in list(macros):
        # p-value macros (...P, ...Pone) also get a ...Rel form carrying the relation: "=0.03" or "<0.001"
        v = macros[k]
        if (k.endswith("P") or k.endswith("Pone")) and (v.startswith("<") or v.replace(".", "", 1).isdigit()):
            macros[k + "Rel"] = v if v.startswith("<") else "=" + v
    for k in sorted(macros):
        lines.append(f"\\newcommand{{\\{k}}}{{{macros[k]}}}")
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf8")
    # Turkish: a comma is the decimal mark there, so thousands get a thin space
    (GEN / "numbers_tr.tex").write_text("\n".join(lines).replace("{,}", "\\,") + "\n", encoding="utf8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdnet", required=True)
    args = ap.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    absorption_law()
    e1s()
    e10()
    idealised()
    masked_precheck()
    loop_precheck()
    real_data(pathlib.Path(args.cdnet))
    verifier_latency()
    if (RES / "e09c_frozen" / "age_profiles.csv").exists():
        retention()
    extended_tables(pathlib.Path(args.cdnet))
    verifier_latency()
    tuning()
    failure_diagnostics(pathlib.Path(args.cdnet))
    fig_mechanism()
    root = pathlib.Path(args.cdnet)
    j11_results(root)
    events()
    e14(root)
    j13()
    e19()
    j12()
    fig_dynamics()
    fig_law()

    retention_per_video()
    fig_iom_bars()
    root = pathlib.Path(args.cdnet)
    short = fig_qualitative(root, QUAL_ROWS_LETTER, "fig_qualitative_short.pdf")
    full = fig_qualitative(root, IOM_VIDEOS, "fig_qualitative.pdf")
    assert all(full[k] == v for k, v in short.items())       # same method-blind rule, same frames
    for name, i in full.items():
        mac(f"Frame{name[0].upper() + name[1:]}", str(i))
    timing_and_heldout_paragraph()
    write_macros()
    readme_results()
    print(f"{len(macros)} macros; tables and figures in {GEN} and {FIG}")


if __name__ == "__main__":
    main()
