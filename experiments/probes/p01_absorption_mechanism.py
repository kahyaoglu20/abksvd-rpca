"""P01 (exploratory): which mechanism governs absorption in the implemented estimator?

Proposition 1 of the proposal says a stationary target is absorbed when the
*accumulated leak energy* S_D·‖q‖² (S_D = (1 − f^D)/(1 − f)) crosses the rank
threshold τ, i.e. when the leak becomes a new counted component. Reading
``core/subspace.py`` suggests two other mechanisms that the proposition does
not contain:

* **L2 — running-mean ramp.** The subspace is not mean-centred, so its top
  component is (close to) the exponentially weighted *mean* of the cleaned
  columns. A constant leak q on Ω is not new in time once the stop lasts; it
  rotates u₁ instead of creating a component, and the fit on Ω then behaves
  like a per-pixel EW mean: with soft cleaning the fit climbs by (1 − f)·κσ
  per frame (linear ramp, independent of target size); with raw learning it
  approaches the target exponentially (time constant n_eff).
* **L3 — transient novel component.** Only the temporally *new* part of the
  leak forms a new component, with energy ‖q‖²·S_D·f^D, which peaks at
  ‖q‖²/(4(1 − f)) and then decays as the stop becomes "the new normal".

The probe runs ``RobustSubspace`` (float32, rank_max 6, MP rank rule, soft
prox, two alternations — exactly as implemented) on a controlled episode and
logs the measured absorption time next to the L1, L2, L3 predictions.

Usage (from the package root):
    python experiments/probes/p01_absorption_mechanism.py --out experiments/results/p01
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import itertools  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))

from abksvd.core import RobustSubspace  # noqa: E402
from abksvd.core.noise import gaussian_threshold, noise_singular_edge  # noqa: E402
from abksvd.detect.components import dilate  # noqa: E402

H, W = 120, 160
SIGMA = 0.012                      # the synthetic camera's noise level
KAPPA = 2.5                        # cleaning threshold (pipeline default)
K_DET = gaussian_threshold(1e-4)   # detection threshold at the pipeline's default P_fa
RANK_MARGIN = 1.5
HOLD = 5                           # frames the residual must stay below K_DET


class Scene:
    """Background = mean image + two slowly varying smooth patterns; i.i.d. Gaussian noise."""

    def __init__(self, rng: np.random.Generator, centred: bool) -> None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        mean = 0.45 + 0.08 * np.cos(2 * np.pi * xx / W) * np.cos(np.pi * yy / H) + 0.05 * np.sin(np.pi * xx / W)
        p1 = np.cos(np.pi * yy / H)
        p2 = np.cos(2 * np.pi * xx / W + 0.3) * np.sin(np.pi * yy / H)
        self.mean = (0.0 if centred else 1.0) * mean.reshape(-1)
        self.P = np.column_stack([p.reshape(-1) / np.linalg.norm(p) for p in (p1, p2)]) * math.sqrt(H * W)
        self.amp = np.array([0.03, 0.02])
        self.period = np.array([420.0, 690.0])
        self.phase = rng.uniform(0, 2 * np.pi, 2)
        self.rng = rng

    def background(self, t: int) -> np.ndarray:
        a = self.amp * np.sin(2 * np.pi * t / self.period + self.phase)
        return (self.mean + self.P @ a).astype(np.float32)

    def frame(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        b = self.background(t)
        return b + SIGMA * self.rng.standard_normal(b.size, dtype=np.float32), b


def predictions(f: float, area: int, contrast: float, op: str, d: int) -> dict[str, float]:
    n_eff = 1.0 / (1.0 - f)
    tau = (RANK_MARGIN * noise_singular_edge(SIGMA, d, n_eff)) ** 2
    lev = KAPPA if op == "soft" else contrast            # leak level per pixel, in σ (raw: whole target)
    q2 = (lev * SIGMA) ** 2 * area
    # L1: accumulated leak energy crosses τ.
    ratio = (1.0 - f) * tau / q2
    l1 = math.ceil(math.log(1.0 - ratio) / math.log(f)) if ratio < 1.0 else math.inf
    # L2: per-pixel EW-mean ramp of the fit on Ω.
    if op == "soft":
        l2 = (contrast - K_DET) / ((1.0 - f) * KAPPA) if contrast > K_DET else 0.0
    else:
        l2 = math.log(K_DET / contrast) / math.log(f) if contrast > K_DET else 0.0
    # L3: transient novel component (1 − f^D) f^D ‖q‖² / (1 − f) crosses τ.
    l3 = math.inf
    if ratio < 0.25:
        g = (1.0 - math.sqrt(1.0 - 4.0 * ratio)) / 2.0   # smaller root of g(1 − g) = ratio, g = 1 − f^D
        l3 = math.ceil(math.log(1.0 - g) / math.log(f))
    return {"tau": tau, "q2": q2, "pred_L1": l1, "pred_L2": l2, "pred_L3": l3}


def run(f: float, side: int, contrast: float, op: str, release: int, seed: int, centred: bool,
        d_max: int, trace: bool) -> dict:
    rng = np.random.default_rng(seed)
    scene = Scene(rng, centred)
    d = H * W
    n_eff = 1.0 / (1.0 - f)
    sub = RobustSubspace(d, rank_max=6, forgetting=f, kappa=KAPPA, prox="soft", rank_margin=RANK_MARGIN)
    # Bootstrap: SVD of 60 clean frames, singular values rescaled to the model's memory.
    M = np.column_stack([scene.frame(t)[0] for t in range(60)]).astype(np.float64)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    sub.seed(U[:, :6], s[:6] * math.sqrt(n_eff / 60), SIGMA)

    omega = np.zeros((H, W), bool)
    r0, c0 = H // 2 - side // 2, W // 2 - side // 2
    omega[r0:r0 + side, c0:c0 + side] = True
    om = omega.reshape(-1)
    age = np.zeros((H, W), np.int32)

    t = 60
    warm = int(min(max(300, 8 * n_eff), 1200))
    rows = []
    absorbed_at, below, peak_rank = None, 0, 0
    for k in range(-warm, d_max):
        x, b = scene.frame(t)
        t += 1
        if k >= 0:
            x = x.copy()
            x[om] += contrast * SIGMA
        proj = sub.project(x)
        # Leverage of this frame in the counted components: Σ v_k² / s_k² (the per-pixel RLS gain).
        r_now = proj.coeffs.size
        lev = float(np.sum(proj.coeffs.astype(np.float64) ** 2 / sub.s[:r_now] ** 2)) if r_now else 0.0
        if op == "soft":
            sub.update(x, proj)
        else:
            e = proj.residual.reshape(H, W)
            out = np.abs(e) > KAPPA * proj.sigma
            age = np.where(out, age + 1, 0).astype(np.int32)
            stale = age > release
            imputed = dilate(out, 1) & ~stale
            sub.update(x, proj, imputed.reshape(-1), raw=stale.reshape(-1) if stale.any() else None)
        if k < 0:
            continue
        z = float(np.median(np.abs(proj.residual[om]))) / proj.sigma
        fit_gain = float(np.mean(proj.background[om] - b[om])) / SIGMA   # target share in the fit, in σ
        peak_rank = max(peak_rank, sub.rank)
        if trace:
            rows.append((k, z, fit_gain, sub.rank, lev, *np.pad(sub.s, (0, 6 - sub.s.size))))
        below = below + 1 if z < K_DET else 0
        if below >= HOLD and absorbed_at is None:
            absorbed_at = k - HOLD + 1
            if not trace:
                break
        if trace and absorbed_at is not None and k > absorbed_at + 60:
            break
    out = {"f": f, "side": side, "area": side * side, "contrast": contrast, "op": op, "release": release,
           "seed": seed, "centred": int(centred), "measured": math.inf if absorbed_at is None else absorbed_at,
           "censored_at": d_max, "peak_rank": peak_rank, "final_orth": sub.orthogonality_error()}
    out.update(predictions(f, side * side, contrast, "soft" if op == "soft" else "raw", d))
    if op != "soft":   # with release, raw learning starts after the release horizon
        for key in ("pred_L1", "pred_L2", "pred_L3"):
            out[key] = out[key] + release + 1
    return out, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="experiments/results/p01")
    ap.add_argument("--quick", action="store_true", help="tiny grid for a smoke test")
    ap.add_argument("--traces-only", action="store_true", help="skip the sweep, write the traces")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fs = (0.95, 0.97, 0.99)
    sides = (3, 6, 10, 15, 22)
    contrasts = (5.0, 10.0, 20.0)
    ops = (("soft", 0), ("release", 0), ("release", 30))
    grid = list(itertools.product(fs, sides, contrasts, ops, (False,)))
    grid += list(itertools.product((0.97,), sides, (10.0,), (("soft", 0),), (True,)))   # no mean image
    if args.quick:
        grid = grid[:3]
    if args.traces_only:
        grid = []

    started = time.time()
    results = []
    for f, side, c, (op, rel), centred in grid:
        d_max = 1500 if f < 0.99 else 2500
        res, _ = run(f, side, c, op, rel, seed=11, centred=centred, d_max=d_max, trace=False)
        results.append(res)
        print(f"f={f:.3f} area={side * side:4d} c={c:4.1f} {op:7s} T={rel:3d} centred={int(centred)}  "
              f"measured {res['measured']:>6}  L1 {res['pred_L1']:>6}  L2 {res['pred_L2']:7.1f}  "
              f"L3 {res['pred_L3']:>6}  peak rank {res['peak_rank']}", flush=True)
    if results:
        with open(out_dir / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)

    # A few full traces to look at the dynamics (cascade, rank, fit ramp).
    for f, side, c, op, rel in [(0.97, 10, 10.0, "soft", 0), (0.97, 22, 10.0, "soft", 0),
                                (0.97, 3, 10.0, "soft", 0), (0.97, 10, 10.0, "release", 0),
                                (0.97, 22, 10.0, "release", 0)]:
        _, rows = run(f, side, c, op, rel, seed=11, centred=False, d_max=1500, trace=True)
        np.savetxt(out_dir / f"trace_f{f}_side{side}_c{c:g}_{op}{rel}.csv", np.array(rows), delimiter=",",
                   header="k,z_median,fit_gain_sigma,rank,leverage,s1,s2,s3,s4,s5,s6", comments="")
    with open(out_dir / "environment.txt", "w") as fh:
        fh.write(f"{platform.platform()} | {platform.processor()} | Python {platform.python_version()} | "
                 f"NumPy {np.__version__} | threads {os.environ.get('OMP_NUM_THREADS')} | "
                 f"elapsed {time.time() - started:.0f} s\n")


if __name__ == "__main__":
    main()
