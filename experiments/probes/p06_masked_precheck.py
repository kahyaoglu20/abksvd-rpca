"""P06 (pre-check for J5): Proposition 3's exact expectation and bound, by Monte Carlo.

E‖â − a‖² = σ² Σ_i 1/(1 − ρ_i) + ‖G⁻¹U_{Mᶜ}ᵀφ_{Ω∖M}‖², ρ_i = eig(U_MᵀU_M);
‖â − a‖ ≤ (‖U_{Mᶜ}ᵀn_{Mᶜ}‖ + ‖U_{Mᶜ}ᵀφ_{Ω∖M}‖)/(1 − ρ).
Basis = smooth image patterns (mean + low-frequency cosines, as the synthetic
camera's background) so masks over a contiguous region carry realistic ρ.

    python experiments/probes/p06_masked_precheck.py
"""
from __future__ import annotations

import math
import pathlib

import numpy as np

H, W, SIGMA, TRIALS = 60, 80, 1.0, 4000


def basis() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    pats = [np.ones((H, W)), np.cos(np.pi * yy / H), np.cos(np.pi * xx / W),
            np.cos(2 * np.pi * xx / W) * np.sin(np.pi * yy / H)]
    Q, _ = np.linalg.qr(np.column_stack([p.reshape(-1) for p in pats]))
    return Q


def main() -> None:
    rng = np.random.default_rng(0)
    U = basis()
    d, r = U.shape
    a = rng.normal(0, 10, r)
    lines = ["mask (rows x cols @ corner) | rho_max | predicted E|err|^2 | measured (MC) | rel.diff | bound holds | bound/measured (median)"]
    for (mh, mw, r0, c0, leak) in [(6, 8, 10, 10, 0.0), (20, 25, 5, 5, 0.0), (40, 50, 0, 0, 0.0),
                                   (55, 75, 0, 0, 0.0), (20, 25, 5, 5, 0.1), (20, 25, 5, 5, 0.3)]:
        M = np.zeros((H, W), bool)
        M[r0:r0 + mh, c0:c0 + mw] = True
        m = M.reshape(-1)
        # target: the masked box itself, contrast 20σ; leakage = a ring of target pixels outside the mask
        phi = np.zeros(d)
        ring = np.zeros((H, W), bool)
        if leak:
            k = max(1, int(round(leak * mh)))
            ring[r0 + mh:min(H, r0 + mh + k), c0:c0 + mw] = True
        phi[ring.reshape(-1)] = 20.0 * SIGMA
        Uc, Um = U[~m], U[m]
        rho = np.linalg.eigvalsh(Um.T @ Um)
        G = np.eye(r) - Um.T @ Um
        leak_term = np.linalg.solve(G, Uc.T @ phi[~m])
        pred = SIGMA ** 2 * np.sum(1 / (1 - rho)) + float(leak_term @ leak_term)
        errs, ok, ratio = [], 0, []
        for _ in range(TRIALS):
            n = rng.normal(0, SIGMA, d)
            x = U @ a + phi + n
            ah = np.linalg.lstsq(Uc, x[~m], rcond=None)[0]
            e = np.linalg.norm(ah - a)
            errs.append(e * e)
            bound = (np.linalg.norm(Uc.T @ n[~m]) + np.linalg.norm(Uc.T @ phi[~m])) / (1 - rho.max())
            ok += e <= bound + 1e-12
            ratio.append(bound / max(e, 1e-12))
        meas = float(np.mean(errs))
        se = float(np.std(errs) / math.sqrt(TRIALS))
        lines.append(f"{mh}x{mw}@({r0},{c0}) leak {leak:.1f} | {rho.max():.3f} | {pred:9.4f} | {meas:9.4f} ± {se:.4f} | "
                     f"{(meas - pred) / pred:+.3f} | {ok}/{TRIALS} | {np.median(ratio):.2f}")
    text = "\n".join(lines)
    out = pathlib.Path(__file__).resolve().parents[1] / "results" / "p06"
    out.mkdir(parents=True, exist_ok=True)
    (out / "precheck.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
