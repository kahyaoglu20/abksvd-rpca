"""Proximal operators for the sparse component.

Each function is the exact proximal map of a penalty φ, applied elementwise:

    prox(x; t) = argmin_z  ½ (z − x)²  +  φ_t(z)

Exactness matters. The IALM convergence argument and the online projection
both assume a true proximal step; ad-hoc "shrinkage" curves that are not
proximal maps (several of the previous release's "non-Gaussian" operators
inflated or annihilated large entries) silently break both.

The family below covers the useful trade-off. ``soft`` is convex and the
default. ``firm`` (MCP) and ``scad`` stop shrinking beyond a knee, so bright
targets keep their true amplitude instead of losing ``t``. ``hard`` is the
limit of that idea. The threshold ``t`` may be a scalar or an array of the
same shape as ``x`` (a weighted penalty, e.g. a spatial prior).

Complex input (radar I/Q) is handled by shrinking the modulus and keeping
the phase, which is the proximal map of the same penalty applied to ``|z|``.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

ArrayLike = np.ndarray
Threshold = float | np.ndarray

# A Python float (not a NumPy scalar) so float32 inputs stay float32 under NEP 50.
_EPS = 1e-30


def _on_modulus(x: ArrayLike, gain: ArrayLike) -> ArrayLike:
    """Return ``x * gain`` where ``gain = shrunk|x| / |x|`` (phase-preserving)."""
    return x * gain


def soft(x: ArrayLike, t: Threshold) -> ArrayLike:
    """Prox of ``t·|z|`` (L1): shrink every entry towards zero by ``t``."""
    if np.iscomplexobj(x):
        mag = np.abs(x)
        return _on_modulus(x, np.maximum(mag - t, 0.0) / np.maximum(mag, _EPS))
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def hard(x: ArrayLike, t: Threshold) -> ArrayLike:
    """Prox of ``(t²/2)·[z ≠ 0]`` (L0): keep entries with ``|x| > t`` untouched."""
    return np.where(np.abs(x) > t, x, 0)


def firm(x: ArrayLike, t: Threshold, gamma: float = 3.0) -> ArrayLike:
    """Prox of the minimax-concave penalty (MCP) with knee ``gamma·t``.

    Soft-like near the threshold, identity beyond ``gamma·t``; unbiased for
    strong targets. Requires ``gamma > 1`` (the prox is then single-valued).
    """
    if gamma <= 1.0:
        raise ValueError("firm thresholding needs gamma > 1")
    mag = np.abs(x)
    middle = (mag - t) * (gamma / (gamma - 1.0))
    shrunk = np.where(mag <= t, 0.0, np.where(mag <= gamma * t, middle, mag))
    return _on_modulus(x, shrunk / np.maximum(mag, _EPS))


def scad(x: ArrayLike, t: Threshold, a: float = 3.7) -> ArrayLike:
    """Prox of the SCAD penalty (Fan & Li, 2001); ``a = 3.7`` is the classic choice."""
    if a <= 2.0:
        raise ValueError("SCAD needs a > 2")
    mag = np.abs(x)
    inner = np.maximum(mag - t, 0.0)
    middle = ((a - 1.0) * mag - a * t) / (a - 2.0)
    shrunk = np.where(mag <= 2.0 * t, inner, np.where(mag <= a * t, middle, mag))
    return _on_modulus(x, shrunk / np.maximum(mag, _EPS))


Prox = Callable[[ArrayLike, Threshold], ArrayLike]

_REGISTRY: dict[str, Prox] = {"soft": soft, "hard": hard, "firm": firm, "scad": scad}


def get_prox(name: str, **shape: float) -> Prox:
    """Look up a proximal operator by name, binding shape parameters (``gamma``, ``a``)."""
    try:
        fn = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown proximal operator {name!r}; choose from {sorted(_REGISTRY)}") from None
    if not shape:
        return fn
    return lambda x, t: fn(x, t, **shape)


def singular_value_threshold(s: np.ndarray, t: float) -> np.ndarray:
    """Prox of ``t·‖L‖_*`` acting on the singular values."""
    return np.maximum(s - t, 0.0)
