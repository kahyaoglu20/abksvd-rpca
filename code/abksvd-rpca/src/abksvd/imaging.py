"""Small, dependency-free image operations used across stages."""
from __future__ import annotations

import math

import numpy as np


def block_mean(img: np.ndarray, factor: int) -> np.ndarray:
    """Downsample by an integer factor with a box filter (crops the ragged edge)."""
    if factor <= 1:
        return np.asarray(img, dtype=np.float32)
    h, w = img.shape[0] // factor, img.shape[1] // factor
    a = np.asarray(img[: h * factor, : w * factor], dtype=np.float32)
    return a.reshape(h, factor, w, factor, *a.shape[2:]).mean(axis=(1, 3))


def resize_bilinear(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear resize to ``(rows, cols)`` with pixel-centre alignment; keeps dtype for uint8."""
    src = np.asarray(img)
    h, w = src.shape[:2]
    oh, ow = int(shape[0]), int(shape[1])
    if (oh, ow) == (h, w):
        return src.copy()
    ys = np.clip((np.arange(oh) + 0.5) * (h / oh) - 0.5, 0, h - 1)
    xs = np.clip((np.arange(ow) + 0.5) * (w / ow) - 0.5, 0, w - 1)
    y0, x0 = ys.astype(np.int64), xs.astype(np.int64)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (ys - y0).astype(np.float32), (xs - x0).astype(np.float32)
    if src.ndim == 3:
        fy, fx = fy[:, None, None], fx[None, :, None]
    else:
        fy, fx = fy[:, None], fx[None, :]
    a = src.astype(np.float32, copy=False)
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    out = top * (1 - fy) + bot * fy
    return (out + 0.5).astype(np.uint8) if src.dtype == np.uint8 else out


def letterbox(img: np.ndarray, size: int, pad_value: int = 114) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Fit an image into a ``size × size`` square keeping aspect; returns ``(img, scale, (pad_x, pad_y))``."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = resize_bilinear(img, (nh, nw))
    out = np.full((size, size) + img.shape[2:], pad_value, dtype=img.dtype)
    py, px = (size - nh) // 2, (size - nw) // 2
    out[py:py + nh, px:px + nw] = resized
    return out, scale, (px, py)


def phase_correlation(ref: np.ndarray, img: np.ndarray, max_shift: float) -> tuple[float, float, float]:
    """Sub-pixel displacement ``(dy, dx)`` of ``img`` relative to ``ref``, plus peak sharpness.

    ``img(p) ≈ ref(p − d)``. Hann-windowed normalised cross-power spectrum;
    the peak is searched within ``±max_shift`` and refined with Foroosh et
    al.'s closed form for the phase-correlation kernel (a parabola is biased
    towards integers and misses half-pixel shifts by ~30 %). Sharpness (peak
    over mean absolute correlation) says how much to trust the estimate:
    flat, featureless views give none.
    """
    h, w = ref.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    A = np.fft.rfft2((ref - ref.mean()) * win)
    B = np.fft.rfft2((img - img.mean()) * win)
    R = B * np.conj(A)
    R /= np.maximum(np.abs(R), 1e-12)
    corr = np.fft.irfft2(R, s=(h, w))
    k = int(math.ceil(max_shift))
    rows = np.r_[0:k + 1, h - k:h]
    cols = np.r_[0:k + 1, w - k:w]
    window = corr[np.ix_(rows, cols)]
    iy, ix = np.unravel_index(int(np.argmax(window)), window.shape)
    py, px = int(rows[iy]), int(cols[ix])

    def refine(c_m: float, c_0: float, c_p: float) -> float:
        # The kernel is a Dirichlet (≈ sinc) lobe: with the stronger neighbour c₁,
        # the offset towards it is c₁ / (c₁ + c₀).
        if c_p >= c_m:
            return 0.0 if c_p <= 0 else float(c_p / (c_p + c_0))
        return 0.0 if c_m <= 0 else -float(c_m / (c_m + c_0))

    dy = py + refine(corr[(py - 1) % h, px], corr[py, px], corr[(py + 1) % h, px])
    dx = px + refine(corr[py, (px - 1) % w], corr[py, px], corr[py, (px + 1) % w])
    dy = dy - h if dy > h / 2 else dy
    dx = dx - w if dx > w / 2 else dx
    sharpness = float(corr[py, px] / max(np.abs(corr).mean(), 1e-12))
    return float(dy), float(dx), sharpness


def align_to(ref: np.ndarray, signal: np.ndarray, factor: int, max_shift: float, iters: int = 2
             ) -> tuple[np.ndarray, np.ndarray, tuple[float, float], float]:
    """Register a full-resolution ``signal`` to a work-grid reference ``ref``.

    Coarse: phase correlation on the grid (global, robust to illumination).
    Fine: Lucas–Kanade translation steps — the residual after alignment is
    linearised as ``∇ref · δ`` and solved by least squares, with pixels
    beyond 3 MAD (moving targets) trimmed. The correction is applied at full
    resolution, because shifting a box-filtered grid by a fraction of a cell
    is aliased. Returns ``(aligned_grid, invalid_grid, (dy, dx) in grid px, sharpness)``.
    """
    x = block_mean(signal, factor)
    dy, dx, sharp = phase_correlation(ref, x, max_shift)
    if sharp <= 5.0:
        return x, np.zeros(x.shape, bool), (0.0, 0.0), sharp
    gy, gx = np.gradient(ref)
    inner = (slice(3, -3), slice(3, -3))
    GX, GY = gx[inner], gy[inner]
    for _ in range(iters):
        aligned, _ = translate(signal, -dy * factor, -dx * factor)
        r = (block_mean(aligned, factor) - ref)[inner]
        keep = np.abs(r - np.median(r)) < 3.0 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        a, b, c = np.sum(GX[keep] ** 2), np.sum(GX[keep] * GY[keep]), np.sum(GY[keep] ** 2)
        det = a * c - b * b
        if det <= 1e-12:
            break
        ex, ey = np.sum(GX[keep] * r[keep]), np.sum(GY[keep] * r[keep])
        ddx, ddy = (c * ex - b * ey) / det, (a * ey - b * ex) / det
        dy, dx = dy - ddy, dx - ddx
        if max(abs(ddx), abs(ddy)) < 0.02:
            break
    if max(abs(dy), abs(dx)) < 0.1 / factor:
        return x, np.zeros(x.shape, bool), (0.0, 0.0), sharp
    aligned, bad = translate(signal, -dy * factor, -dx * factor)
    return block_mean(aligned, factor), block_mean(bad.astype(np.float32), factor) > 0, (dy, dx), sharp


def translate(img: np.ndarray, dy: float, dx: float, fill: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
    """Translate content by ``(dy, dx)``: ``out(p) = img(p − d)``.

    Near-integer shifts use an exact roll; others the Fourier shift theorem
    (exact for band-limited images). The wrapped-around border is reported
    as invalid and, if ``fill`` is given, taken from it.
    Returns ``(shifted, invalid_mask)``.
    """
    h, w = img.shape
    iy, ix = round(dy), round(dx)
    if abs(dy - iy) < 0.15 and abs(dx - ix) < 0.15:
        out = np.roll(img, (iy, ix), axis=(0, 1))
        dy, dx = float(iy), float(ix)
    else:
        ky = np.fft.fftfreq(h)[:, None]
        kx = np.fft.rfftfreq(w)[None, :]
        ramp = np.exp(-2j * np.pi * (ky * dy + kx * dx))
        out = np.fft.irfft2(np.fft.rfft2(img) * ramp, s=(h, w)).astype(np.float32)
    invalid = np.zeros((h, w), bool)
    by, bx = int(math.ceil(abs(dy))), int(math.ceil(abs(dx)))
    if by:
        invalid[:by] |= dy > 0
        invalid[h - by:] |= dy < 0
    if bx:
        invalid[:, :bx] |= dx > 0
        invalid[:, w - bx:] |= dx < 0
    if fill is not None:
        out[invalid] = fill[invalid]
    return out, invalid
