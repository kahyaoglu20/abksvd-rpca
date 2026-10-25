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
                "SuBSENSE": 0.6569, "PAWCS": 0.7764}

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
        key = {"GMM (Stauffer--Grimson)": "OffGmmSG", "GMM (Zivkovic)": "OffGmmZ", "pROST": "OffProst",
               "SuBSENSE": "OffSubsense", "PAWCS": "OffPawcs"}[name]
        mac(key, f3(val))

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



# ----------------------------------------------------------------------------- new figures

QUAL_ROWS_LETTER = ("sofa", "streetLight", "abandonedBox")


def fig_mechanism() -> None:
    """Fig.: residual contrast of a stopped target vs the law (experiments/e01_traces.py)."""
    meta = json.loads((RES / "e01_traces" / "meta.json").read_text())
    clean_rank = np.array(meta["clean_rank"])
    fig, axes = plt.subplots(2, 2, figsize=(style.COLUMN, 1.9), sharex=True,
                             gridspec_kw={"height_ratios": (2.4, 1.0), "hspace": 0.12, "wspace": 0.12})
    span = 60
    for col, side in enumerate((4, 32)):
        a = np.loadtxt(RES / "e01_traces" / f"side{side}.csv", delimiter=",", skiprows=1)
        k, zm, rank, zp = a[:span, 0], a[:span, 1], a[:span, 2], a[:span, 3]
        top, bot = axes[0, col], axes[1, col]
        top.axhline(meta["kappa_det"], color=style.GREY, lw=0.8, ls=":")
        top.plot(k, zm, color=style.BLUE, label="measured")
        top.plot(k, zp, color=style.ORANGE, ls="--", label="predicted (Lemma 2)")
        cross = meta[f"side{side}_pred_crossing"]
        if 0 <= cross < span:
            top.axvline(cross, color=style.INK, lw=0.7, ls="-.")
            top.text(cross + 1.5, 6.9, "predicted\ncrossing", fontsize=6.2, color=style.INK, va="top")
        top.set_ylim(0, 11)
        top.set_yticks([0, 5, 10])
        top.set_title(rf"$|\Omega|={side * side}$", pad=2)
        bot.step(k, clean_rank[:span], where="post", color=style.GREY, lw=0.9, label="no target")
        bot.step(k, rank, where="post", color=style.BLUE, lw=0.9, label="with target")
        bot.set_ylim(0.5, 4.5)
        bot.set_yticks([1, 2, 3, 4])
        bot.set_xlabel("frames since the stop")
    axes[0, 0].text(span - 1, meta["kappa_det"] + 0.25, r"$\kappa_{\mathrm{det}}$", ha="right", fontsize=6.5,
                    color=style.MUTED)
    for side, name in ((4, "Small"), (32, "Large")):
        a = np.loadtxt(RES / "e01_traces" / f"side{side}.csv", delimiter=",", skiprows=1)
        mac(f"Trace{name}Meas", str(int(np.argmax(a[:, 1] < meta["kappa_det"]))))
        mac(f"Trace{name}Pred", str(int(np.argmax(a[:, 3] < meta["kappa_det"]))))
        mac(f"Trace{name}Area", str(side * side))
    mac("TraceLargeCross", str(meta["side32_pred_crossing"]))
    axes[0, 0].set_ylabel(r"residual contrast ($\sigma$)")
    axes[1, 0].set_ylabel("counted rank")
    axes[0, 1].tick_params(labelleft=False)
    axes[1, 1].tick_params(labelleft=False)
    axes[0, 1].legend(loc="center", bbox_to_anchor=(0.52, 0.2), handlelength=1.3, handletextpad=0.4,
                      borderaxespad=0.1,
                      fontsize=6.0)
    axes[1, 0].legend(*axes[1, 1].get_legend_handles_labels(), loc="upper left", handlelength=1.2, ncol=2,
                      columnspacing=0.8, borderaxespad=0.1)
    style.save(fig, FIG / "fig_mechanism.pdf")


def fig_iom_bars() -> None:
    """Fig.: IOM F-measure of every method compared (macros must exist)."""
    rows = [("V2 (verified loop)", float(macros["LovoIOM"]), style.BLUE),
            ("V0 (loop, no verifier)", float(macros["VzeroIOM"]), style.ORANGE),
            ("No feedback", float(macros["OffIOM"]), style.GREY)]
    rows += [(label, float(macros[f"{key.capitalize()}IOM"]), style.AQUA) for label, key in BASELINES]
    rows += [(name.replace("--", "–") + "$^{\\ast}$", val, "#b9b8b2") for name, val in OFFICIAL_IOM.items()]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(style.COLUMN, 1.85))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], height=0.62, color=[r[2] for r in rows], edgecolor="white", linewidth=0.8)
    for yi, (_, v, _c) in zip(y, rows):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=6.2, color=style.INK)
    oracle = float(macros["OracleIOM"])
    ax.axvline(oracle, color=style.INK, lw=0.7, ls="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 0.86)
    ax.set_xlabel("F-measure, intermittent object motion (6 videos)")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=style.BLUE, label="verified loop"),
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
    fig, ax = plt.subplots(figsize=(style.COLUMN, 2.0))
    offsets = {"V0": (5, -3, "left"), "OR-PCA": (-3, 5, "center"), "no feedback": (0, -10, "center"),
               "NORST": (-4, 4, "right")}
    for name, x, y, c in pts:
        ax.scatter([x], [y], s=26, color=c, edgecolors="white", linewidths=0.8, zorder=3)
        label = name + (" = V3" if name == "V2" else "")
        dx, dy, ha = offsets.get(name, (4, 3, "left"))
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=style.INK,
                    ha=ha)
    ax.set_xlabel("development split, mean F-measure (25 videos)")
    ax.set_ylabel("IOM F-measure")
    ax.set_xlim(0.43, 0.70)
    ax.set_ylim(0.20, 0.66)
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

    # E1 accuracy breakdown
    rows = list(csv.DictReader(open(RES / "e01" / "raw.csv")))
    for r in rows:
        for k, v in r.items():
            if k != "op":
                r[k] = float(v)
    head = [r for r in rows if r["contrast"] >= 10 and r["measured"] >= 0]

    def stats(sel):
        a = np.array([abs(r["pred"] - r["measured"]) for r in sel])
        rel = np.array([abs((r["pred"] - r["release"]) - (r["measured"] - r["release"])) / max(r["measured"] - r["release"], 1)
                        for r in sel])
        return len(sel), np.median(a), 100 * np.mean(a <= 3), np.median(rel)
    out = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
           "Subset & Runs & Median $|e|$ & Within 3 & Median rel.\\ err. \\\\", "\\midrule"]
    groups = [("All (contrast $\\ge 10\\sigma$)", head),
              ("Soft cleaning", [r for r in head if r["op"] == "soft"]),
              ("Impute + release", [r for r in head if r["op"] == "release"])]
    groups += [(f"$f={f:g}$", [r for r in head if r["f"] == f]) for f in sorted({r["f"] for r in head})]
    groups += [(rf"Activity ${a:g}\times$",[r for r in head if r["activity"] == a]) for a in sorted({r["activity"] for r in head})]
    for name, sel in groups:
        n, med, w3, rel = stats(sel)
        n_txt = f"{n:,}".replace(",", "{,}")
        out.append(f"{name} & {n_txt} & {med:.0f} & {w3:.0f}\\,\\% & {rel:.3f} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_e1.tex").write_text("\n".join(out) + "\n", encoding="utf8")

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
                "(\\TimeVtwoPninetyfive\\,ms) with it; on the same videos at $160\\times120$, the baselines take "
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
        ("Verified loop V2 (ours)", m["LovoIOM"], m["VtwoDev"], m["HeldVtwo"], m["OverallVtwo"], m["TimeVtwoMean"]),
        ("Loop without verifier V0 (ours)", m["VzeroIOM"], m["VzeroDev"], m["HeldVzero"], m["OverallVzero"],
         m["TimeVzeroMean"]),
        ("No feedback (ours)", m["OffIOM"], m["OffDev"], m["HeldOff"], m["OverallOff"], "--"),
    ]
    for label, key in BASELINES:
        k = key.capitalize()
        rows.append((f"{label} (our run)", m[f"{k}IOM"], m[f"{k}Dev"], m[f"Held{k}"], m[f"Overall{k}"],
                     m[f"Time{k}Mean"]))
    lines = ["<!-- results:start (written by paper/scripts/make_artifacts.py; do not edit) -->",
             "| Method | IOM F (test) | Development F | Held-out F | All 11 categories | ms/frame |",
             "|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    lines += ["",
              f"Oracle masks (diagnostic reference): IOM F {m['OracleIOM']}. Absorption law: median error "
              f"{m['EoneMedAbs']} frames over {m['EoneHead'].replace('{,}', ',')} synthetic runs; the accumulated-leak "
              f"rule declares {m['EoneNever'].replace('{,}', ',')} absorbed runs never absorbed. Cost: one idle desktop "
              f"core; ours at 320x240 (V2 95th percentile {m['TimeVtwoPninetyfive']} ms, synchronous verifier), "
              "baselines at 160x120 in MATLAB.",
              "<!-- results:end -->"]
    text = readme.read_text(encoding="utf8")
    start, end = text.find("<!-- results:start"), text.find("<!-- results:end -->")
    assert start >= 0 and end > start, "README.md lacks the results markers"
    end += len("<!-- results:end -->")
    readme.write_text(text[:start] + "\n".join(lines) + text[end:], encoding="utf8")


def write_macros() -> None:
    lines = ["% Generated by paper/scripts/make_artifacts.py — do not edit."]
    for k in sorted(macros):
        lines.append(f"\\newcommand{{\\{k}}}{{{macros[k]}}}")
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdnet", required=True)
    args = ap.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    absorption_law()
    idealised()
    masked_precheck()
    loop_precheck()
    real_data(pathlib.Path(args.cdnet))
    if (RES / "e09c_frozen" / "age_profiles.csv").exists():
        retention()
    extended_tables(pathlib.Path(args.cdnet))
    verifier_latency()
    tuning()
    failure_diagnostics(pathlib.Path(args.cdnet))
    fig_mechanism()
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
