"""Robust scale estimation and the statistics that turn it into thresholds.

Every threshold in the system is expressed in units of a *robustly estimated*
noise scale, never in raw sensor units. That single convention is what makes
the pipeline sensor-agnostic: a 12-bit thermal core, an 8-bit webcam and a
log-power radar map all produce residuals whose scale is measured, not assumed.
"""
from __future__ import annotations

import math

import numpy as np

MAD_TO_SIGMA = 1.482602218505602  # 1 / Φ⁻¹(3/4): makes the MAD consistent for Gaussian noise


def robust_sigma(x: np.ndarray, stride: int = 1) -> float:
    """Gaussian-consistent scale from the median absolute deviation.

    Tolerates up to half of the entries being outliers (targets, glints).
    ``stride`` subsamples the flattened input; the median of a few thousand
    samples is already accurate to a few percent and costs a fraction of a
    full pass on large frames.
    """
    v = np.asarray(x).reshape(-1)[:: max(1, int(stride))]
    if v.size == 0:
        return 0.0
    if np.iscomplexobj(v):
        # Circular complex Gaussian: |z| is Rayleigh, median(|z|) = σ·sqrt(ln 4) per component pair.
        return float(np.median(np.abs(v)) / math.sqrt(math.log(4.0)))
    med = np.median(v)
    return float(MAD_TO_SIGMA * np.median(np.abs(v - med)))


def norm_ppf(p: float) -> float:
    """Inverse of the standard normal CDF (Acklam's rational approximation + one Halley step).

    Accurate to ~1e-15 over (0, 1); avoids a SciPy dependency for a scalar.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    lo = 0.02425
    if p < lo:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    elif p > 1.0 - lo:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    # Halley refinement against the exact CDF.
    e = 0.5 * math.erfc(-x / math.sqrt(2.0)) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(0.5 * x * x)
    return x - u / (1.0 + 0.5 * x * u)


def gaussian_threshold(pfa: float, two_sided: bool = True) -> float:
    """z-score whose exceedance probability under N(0, 1) noise is ``pfa`` per pixel."""
    if not 0.0 < pfa < 1.0:
        raise ValueError("pfa must lie strictly between 0 and 1")
    tail = pfa / 2.0 if two_sided else pfa
    return norm_ppf(1.0 - tail)


def noise_singular_edge(sigma: float, rows: int, cols: float) -> float:
    """Largest singular value expected from pure noise (Marchenko–Pastur edge).

    For a ``rows × cols`` matrix of i.i.d. entries with standard deviation
    ``sigma``, the top singular value concentrates at ``sigma·(√rows + √cols)``.
    Background components must rise clearly above this edge to count as rank.
    """
    return float(sigma) * (math.sqrt(rows) + math.sqrt(max(cols, 1.0)))
