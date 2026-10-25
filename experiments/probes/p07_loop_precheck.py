"""P07 (pre-check for J4): Prop 6′(2) resettable-clock persistence and Prop 7 quantile rule.

(a) Mean time until a gap of length T in a Poisson process of rate λ, simulated
    in discrete frames (30 fps), vs (e^{λT} − 1)/λ.
(b) Empirical argmin of J(T) = c_abs n_o E(D − T)_+ + c_err n_e E min(E, T) over a
    grid, for log-normal and bimodal stop laws and ghost errors (E = ∞), vs the
    quantile T* = F_D^{-1}(1 − q).

    python experiments/probes/p07_loop_precheck.py
"""
from __future__ import annotations

import math
import pathlib

import numpy as np

FPS = 30.0


def gap_time(rng, lam: float, T: float, n: int = 4000) -> np.ndarray:
    """Frames until T seconds pass without a reset; resets i.i.d. per frame with p = λ/fps."""
    p, need = lam / FPS, int(round(T * FPS))
    out = np.empty(n)
    for k in range(n):
        t = run = 0
        while run < need:
            # jump to the next reset (geometric gap) instead of looping frame by frame
            g = rng.geometric(p) if p > 0 else need + 1
            if g > need - run:
                t += need - run
                run = need
            else:
                t += g
                run = 0
        out[k] = t / FPS
    return out


def main() -> None:
    rng = np.random.default_rng(0)
    lines = ["(a) resettable clock: lambda [1/s], T_p [s], predicted (e^{lT}-1)/l, measured mean ± se"]
    for lam, T in [(0.05, 15), (0.1, 15), (0.2, 15), (0.1, 5), (0.1, 30)]:
        x = gap_time(rng, lam, T)
        pred = (math.exp(lam * T) - 1) / lam
        lines.append(f"  {lam:5.2f} {T:4.0f}  pred {pred:8.1f}  meas {x.mean():8.1f} ± {x.std() / math.sqrt(x.size):.1f}")
    lines.append("(b) horizon: law of D, q, quantile T*, empirical argmin over a 0.5 s grid up to 2000 s")
    grid = np.arange(0, 2000.5, 0.5)
    laws = {"lognormal(mu=ln 20 s, s=1)": rng.lognormal(math.log(20), 1.0, 200_000),
            "bimodal: 70% light 30-60 s, 30% parking lognormal(ln 600, 0.7)":
                np.where(rng.random(200_000) < 0.7, rng.uniform(30, 60, 200_000), rng.lognormal(math.log(600), 0.7, 200_000))}
    for name, D in laws.items():
        for q in (0.05, 0.2, 0.5):
            # c_abs n_o = 1, c_err n_e = q, ghosts: E = inf -> E min(E, T) = T
            J = np.array([np.mean(np.maximum(D - T, 0.0)) + q * T for T in grid])
            t_emp = grid[int(np.argmin(J))]
            t_star = float(np.quantile(D, 1 - q))
            lines.append(f"  {name[:40]:40s} q={q:4.2f}  T*={t_star:7.1f}  argmin={t_emp:7.1f}")
    text = "\n".join(lines)
    out = pathlib.Path(__file__).resolve().parents[1] / "results" / "p07"
    out.mkdir(parents=True, exist_ok=True)
    (out / "precheck.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
