"""Constant-velocity Kalman filter in image coordinates.

State ``[x, y, vx, vy]`` in pixels and pixels/second; white-acceleration
process noise; measurement of the centre with a per-detection covariance.
Time steps come from sensor timestamps, so frame drops and jitter are
handled correctly instead of assuming a fixed rate. The Joseph-form update
keeps ``P`` symmetric positive definite in float arithmetic.
"""
from __future__ import annotations

import numpy as np

H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
_I4 = np.eye(4)


class CVKalman:
    __slots__ = ("x", "P", "accel_std")

    def __init__(self, center: tuple[float, float], R: np.ndarray, accel_std: float,
                 velocity_std: float) -> None:
        self.x = np.array([center[0], center[1], 0.0, 0.0])
        self.P = np.zeros((4, 4))
        self.P[:2, :2] = R
        self.P[2, 2] = self.P[3, 3] = velocity_std ** 2
        self.accel_std = float(accel_std)

    def predict(self, dt: float) -> None:
        if dt <= 0.0:
            return
        F = np.array([[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        q = self.accel_std ** 2
        a, b, c = dt ** 4 / 4.0, dt ** 3 / 2.0, dt ** 2
        Q = q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation_cov(self, R: np.ndarray) -> np.ndarray:
        return self.P[:2, :2] + R

    def update(self, z: tuple[float, float], R: np.ndarray) -> None:
        S = self.innovation_cov(R)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z) - self.x[:2])
        A = _I4 - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T

    @property
    def center(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])


def mahalanobis_sq(kfs: list[CVKalman], centers: np.ndarray, covs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Squared Mahalanobis distances (N×M) of detection centres to tracks, and ``ln|S|`` per pair."""
    n, m = len(kfs), len(centers)
    if n == 0 or m == 0:
        return np.zeros((n, m)), np.zeros((n, m))
    X = np.array([kf.x[:2] for kf in kfs])                    # N×2
    P = np.array([kf.P[:2, :2] for kf in kfs])                # N×2×2
    S = P[:, None] + covs[None]                               # N×M×2×2
    d = centers[None] - X[:, None]                            # N×M×2
    det = S[..., 0, 0] * S[..., 1, 1] - S[..., 0, 1] * S[..., 1, 0]
    det = np.maximum(det, 1e-12)
    # Closed-form 2×2 inverse quadratic form.
    q = (S[..., 1, 1] * d[..., 0] ** 2 - (S[..., 0, 1] + S[..., 1, 0]) * d[..., 0] * d[..., 1]
         + S[..., 0, 0] * d[..., 1] ** 2) / det
    return q, np.log(det)
