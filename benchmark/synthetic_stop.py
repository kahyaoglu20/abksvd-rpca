"""Synthetic stopped-target episodes (the E1 generator of the paper), written to .npz.

Scene: 120x160 grid, a smooth mean image plus slowly drifting smooth patterns, i.i.d. Gaussian
noise sigma = 0.012, values near [0, 1]. One square target of the given side and contrast (in units
of sigma) is added from frame t0 on and never leaves. The clean stream (same noise realisation, no
target) is written beside it, so that an absorption predictor can be evaluated from the clean
background alone.

    python benchmark/synthetic_stop.py --seed 101 --side 8 --contrast 10 --t0 400 --frames 1100 \
        --out episode.npz

Absorption, as scored in the paper: the median residual of the method's background estimate over
the support falls below the method's detection threshold (3.89 sigma for the paper's estimator)
and stays there for 5 frames; the absorption time counts frames after t0.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
import absorption_lib as al  # noqa: E402  (the implementation used in the paper)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--side", type=int, default=8)
    ap.add_argument("--contrast", type=float, default=10.0)
    ap.add_argument("--t0", type=int, default=400)
    ap.add_argument("--frames", type=int, default=1100)
    ap.add_argument("--activity", type=float, default=1.0, help="scale of the drifting patterns")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = al.SceneSpec()
    spec.drift_amp = tuple(a * args.activity for a in spec.drift_amp)
    scene = al.Scene(spec, np.random.default_rng(args.seed))
    om = al.square_support(spec, args.side).reshape(-1)
    clean = np.empty((args.frames, scene.d), np.float32)
    for t in range(args.frames):
        clean[t] = scene.background(t) + scene.noise()
    target = clean.copy()
    target[args.t0:, om] += np.float32(args.contrast * spec.sigma)
    np.savez_compressed(pathlib.Path(args.out), clean=clean, target=target, support=om.reshape(spec.h, spec.w),
                        t0=args.t0, sigma=spec.sigma, contrast=args.contrast, shape=(spec.h, spec.w))
    print(f"wrote {args.out}: {args.frames} frames of {spec.h}x{spec.w}, target side {args.side} from t0={args.t0}")


if __name__ == "__main__":
    main()
