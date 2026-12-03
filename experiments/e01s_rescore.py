"""E1-S (J11 §3.1): E1 re-scored with Theorem 1(b) and with a-priori predictors.

Offline: reads E1's raw results, its archived clean passes and P11's pre-onset leverages; no
estimator is run. Predictors (all from the clean background only):

* ``energy``    1.0.0 rule: crossing when Σ_j A f^j ι² + F ≥ T (must reproduce raw.csv exactly)
* ``secular``   Theorem 1(b), central term: crossing when Σ_{j<L} A f^j ι_{k−j}² / (T − F f^j) ≥ 1
* ``capture``   secular + partial capture: after a crossing the target's residual is multiplied by
                1 − cos²θ, cos²θ = 1/(A λ* ‖(λ* − F W)^{−1} b‖²); absorption on that residual
* ``prior_r``   a-priori scalar ramp with h̄ = r₀(1 − f), secular crossing
* ``prior_h``   a-priori scalar ramp with h̄ = mean leverage over the ⌈n_eff⌉ frames before onset
* bracket       [D_lo, D_hi] from Theorem 1(b) with x = ln 60 (both sides hold with probability ≥ 1 − 4/60 ≈ 0.933 at each time)

Units are those of E1 (scene σ): A = |Ω|, F = d(σ̂/σ)², T = τ/σ², L = ⌈8 n_eff⌉.

    python experiments/e01s_rescore.py
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import absorption_lib as al  # noqa: E402
from e01_absorption_law import predict as predict_100  # noqa: E402

RES = HERE / "results"
OUT = RES / "e01s"
KAPPA = 2.5
X_BRACKET = math.log(60.0)
RNG = np.random.default_rng(0)


def secular_root(bsq: np.ndarray, fj: np.ndarray, A: float, F: float) -> float:
    """Largest root of 1 = A Σ b_j² / (λ − F f^j) (b_0 ≠ 0), by bisection on (F, F + A‖b‖²]."""
    lo, hi = F, F + A * float(bsq.sum())
    if hi <= lo:
        return lo
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if A * float(np.sum(bsq / (mid - F * fj))) > 1.0:
            lo = mid
        else:
            hi = mid
    return hi


def run_law(base, f, area, contrast, op, release, d, *, crossing="secular", capture=False, h_const=None,
            bracket=False):
    Z = np.asarray(base["z"])
    n = Z.shape[0]
    R = np.diag(np.asarray(base["s0"], np.float64) ** 2)
    db = np.zeros(R.shape[0])
    g = 0.0
    n_eff = 1.0 / (1.0 - f)
    ratio = base["sigma_hat"] / al.SceneSpec().sigma
    T = (1.5 * ratio * (math.sqrt(d) + math.sqrt(n_eff))) ** 2
    F = d * ratio ** 2
    L = int(math.ceil(8.0 * n_eff))
    fj = f ** np.arange(L)
    hist = np.zeros(L)                       # innovations, newest first
    E = 0.0
    counted = False
    cos2 = 0.0
    below, d_lev, d_rank = 0, -1, -1
    d_lo = d_hi = -1
    s = math.sqrt(2 * X_BRACKET)
    for k in range(n):
        delta = g if h_const is not None else float(db @ Z[k])
        resid = contrast - delta
        eff = resid * (1.0 - cos2) if capture else resid
        if op == "soft":
            innov = KAPPA if eff > KAPPA else eff
        else:
            innov = 0.0 if k < release else eff
        hist = np.roll(hist, 1)
        hist[0] = innov
        bsq = fj * hist ** 2
        E = f * E + area * innov ** 2
        if crossing == "energy":
            hit = E + F >= T
        else:
            hit = area * float(np.sum(bsq / (T - F * fj))) >= 1.0
        if hit and d_rank < 0:
            d_rank = k + 1
        if capture:
            if area * float(np.sum(bsq / (T - F * fj))) >= 1.0:
                lam = secular_root(bsq, fj, area, F)
                q2 = float(np.sum(bsq / (lam - F * fj) ** 2))
                cos2 = min(1.0, 1.0 / (area * lam * q2)) if q2 > 0 else 0.0
            else:
                cos2 = 0.0
        if bracket:
            nb = math.sqrt(float(bsq.sum()))
            upper = (math.sqrt(F) + math.sqrt(n_eff) + s) ** 2 + 2 * math.sqrt(area) * nb * (math.sqrt(n_eff) + s) \
                + area * nb ** 2
            if d_lo < 0 and upper >= T:
                d_lo = k + 1
            corr = 2 * math.sqrt(F * X_BRACKET) + 2 * s * math.sqrt(area) * nb
            if d_hi < 0 and area * float(np.sum(bsq / (T + corr - F * fj))) >= 1.0:
                d_hi = k + 1
        if h_const is not None:
            g += h_const * innov
        else:
            z = Z[k]
            R = f * R + np.outer(z, z)
            db = db + np.linalg.solve(R, z) * innov
        below = below + 1 if eff < al.K_DET else 0
        if below >= al.HOLD and d_lev < 0:
            d_lev = k - al.HOLD + 1
        done = d_lev >= 0 and (capture or d_rank >= 0) and (not bracket or (d_lo >= 0 and d_hi >= 0))
        if done:
            break
    if capture:
        pred = d_lev
    else:
        cands = [v for v in (d_lev, d_rank) if v >= 0]
        pred = min(cands) if cands else -1
    return {"pred": pred, "lev": d_lev, "rank": d_rank, "lo": d_lo, "hi": d_hi}


def load_rows():
    rows = list(csv.DictReader(open(RES / "e01" / "raw.csv")))
    for r in rows:
        for k, v in r.items():
            if k != "op":
                r[k] = float(v)
    return rows


def score(rows, key):
    """Errors after release; runs predicted 'never' count as failures (not skipped)."""
    a, rel, x2, never = [], [], [], 0
    for r in rows:
        m = r["measured"] - r["release"]
        if r[key] < 0:
            never += 1
            x2.append(False)
            continue
        p = r[key] - r["release"]
        a.append(abs(p - m))
        rel.append(abs(p - m) / max(m, 1.0))
        pp, mm = max(p, 1.0), max(m, 1.0)
        x2.append(pp / mm <= 2.0 and mm / pp <= 2.0)
    a, rel = np.array(a), np.array(rel)
    idx = RNG.integers(0, rel.size, (2000, rel.size))
    meds = np.median(rel[idx], axis=1)
    return {"n": len(rows), "never": never, "med_abs": float(np.median(a)), "within3": float(np.mean(a <= 3)),
            "within_x2": float(np.mean(x2)), "med_rel": float(np.median(rel)),
            "med_rel_lo": float(np.percentile(meds, 2.5)), "med_rel_hi": float(np.percentile(meds, 97.5)),
            "p90_rel": float(np.percentile(rel, 90))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load_rows() if r["contrast"] >= 10]
    d = al.SceneSpec().h * al.SceneSpec().w
    cache = {}
    mismatch = 0
    for i, r in enumerate(rows):
        key = (r["f"], int(r["seed"]), r["activity"])
        if key not in cache:
            z = np.load(RES / "e01" / "clean" / f"f{key[0]}_seed{key[1]}_act{key[2]}.npz")
            pre = np.load(RES / "p11" / f"pre_f{key[0]}_seed{key[1]}_act{key[2]}.npz")
            n_eff = int(math.ceil(1.0 / (1.0 - key[0])))
            cache[key] = ({"z": z["z"], "s0": z["s0"], "sigma_hat": float(z["sigma_hat"])},
                          float(np.mean(pre["pre_h"][-n_eff:])))
        base, h_pre = cache[key]
        args = (base, r["f"], int(r["area"]), r["contrast"], r["op"], int(r["release"]), d)
        lev100, rank100, pred100 = predict_100(*args)
        mismatch += (lev100, rank100, pred100) != (r["pred_lev"], r["pred_rank"], r["pred"])
        en = run_law(*args, crossing="energy")
        mismatch += (en["lev"], en["rank"], en["pred"]) != (r["pred_lev"], r["pred_rank"], r["pred"])
        sec = run_law(*args, crossing="secular", bracket=True)
        cap = run_law(*args, crossing="secular", capture=True)
        r0 = int(r["onset_rank"])
        pr = run_law(*args, crossing="secular", h_const=r0 * (1.0 - r["f"]))
        ph = run_law(*args, crossing="secular", h_const=h_pre)
        r.update({"pred_energy": en["pred"], "pred_secular": sec["pred"], "rank_secular": sec["rank"],
                  "pred_capture": cap["pred"], "pred_prior_r": pr["pred"], "pred_prior_h": ph["pred"],
                  "bracket_lo": sec["lo"], "bracket_hi": sec["hi"], "h_pre": h_pre})
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)
    with open(OUT / "rescored.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out = {"runs": len(rows), "reproduction_mismatches": mismatch, "predictors": {}, "strata": {}}
    names = {"pred": "1.0.0 (energy)", "pred_secular": "secular", "pred_capture": "secular + capture",
             "pred_prior_r": "a-priori, h = r0(1-f)", "pred_prior_h": "a-priori, pre-onset mean h"}
    for k in names:
        out["predictors"][k] = score(rows, k)
    for k in ("pred", "pred_capture", "pred_prior_h"):
        for label, sel in ([(f"op={op}", [r for r in rows if r["op"] == op]) for op in ("soft", "release")]
                           + [(f"f={f}", [r for r in rows if r["f"] == f]) for f in (0.9, 0.95, 0.97, 0.99)]
                           + [(f"r0={q}", [r for r in rows if int(r["onset_rank"]) == q]) for q in (1, 2, 3)]):
            out["strata"][f"{k} {label}"] = score(sel, k)
    # crossing time: 1.0.0 energy rule vs secular rule (runs where both crossings exist)
    for k in ("pred_rank", "rank_secular"):
        sel = [r for r in rows if r["measured_cross"] >= 0 and r[k] >= 0]
        dd = np.array([r[k] - r["measured_cross"] for r in sel])
        out[f"cross_{k}"] = {"n": len(sel), "median": float(np.median(dd)), "q25": float(np.percentile(dd, 25)),
                             "q75": float(np.percentile(dd, 75)),
                             "predicted_never_observed": sum(1 for r in rows if r[k] >= 0 and r["measured_cross"] < 0),
                             "observed_never_predicted": sum(1 for r in rows if r[k] < 0 and r["measured_cross"] >= 0)}
    # bracket coverage: measured crossing inside [lo, hi]; censoring at the end of the target pass
    inside = 0
    for r in rows:
        lo, hi, mc = r["bracket_lo"], r["bracket_hi"], r["measured_cross"]
        end = r["measured"] + al.HOLD - 1
        if mc >= 0:
            ok = (lo < 0 or lo <= mc) and lo >= 0 and (hi < 0 or mc <= hi)
        else:
            ok = hi < 0 or hi > end
        inside += ok
    out["bracket"] = {"x": X_BRACKET, "coverage": inside / len(rows), "n": len(rows)}
    # release cluster of the review (side 14, f = 0.90, contrast 10, release)
    cl = [r for r in rows if r["op"] == "release" and r["side"] == 14 and r["f"] == 0.9 and r["contrast"] == 10]
    out["release_cluster"] = {k: score(cl, k) for k in ("pred", "pred_secular", "pred_capture")}
    # Corollary (i): soft cleaning, leverage regime: measured time vs (γ − κ_det)/(κ h̄)
    lev = [r for r in rows if r["op"] == "soft" and not (0 <= r["measured_cross"] <= r["measured"] + 1)]
    from scipy.stats import spearmanr
    rho = spearmanr([r["measured"] for r in lev], [(r["contrast"] - al.K_DET) / (KAPPA * r["h_pre"]) for r in lev])
    out["corollary_i"] = {"n": len(lev), "spearman": float(rho.statistic), "p": float(rho.pvalue)}
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1))
    lines = [f"E1-S: {len(rows)} headline runs; reproduction mismatches vs raw.csv: {mismatch}"]
    for k, v in out["predictors"].items():
        lines.append(f"  {names[k]:30s} never {v['never']:4d}  |e| med {v['med_abs']:5.1f}  within3 {v['within3']:.2f}"
                     f"  within x2 {v['within_x2']:.3f}  rel med {v['med_rel']:.3f} [{v['med_rel_lo']:.3f},"
                     f" {v['med_rel_hi']:.3f}]  p90 rel {v['p90_rel']:.2f}")
    for k in ("cross_pred_rank", "cross_rank_secular"):
        lines.append(f"  {k}: {out[k]}")
    lines.append(f"  bracket coverage {out['bracket']['coverage']:.3f}")
    lines.append(f"  release cluster: " + "; ".join(f"{k} med|e| {v['med_abs']:.0f} within x2 {v['within_x2']:.2f}"
                                                   for k, v in out["release_cluster"].items()))
    lines.append(f"  corollary (i): spearman {out['corollary_i']['spearman']:.3f} (n={out['corollary_i']['n']})")
    for k, v in out["strata"].items():
        lines.append(f"  {k:34s} n={v['n']:4d} never {v['never']:3d} within x2 {v['within_x2']:.3f} rel med {v['med_rel']:.3f} p90 {v['p90_rel']:.2f}")
    (OUT / "analysis.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
