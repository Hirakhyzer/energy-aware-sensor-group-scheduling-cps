"""Kalman prediction and numerically stable Joseph-form measurement updates."""
from __future__ import annotations

import numpy as np


def _check_prior(state: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(state, dtype=float)
    P = np.asarray(covariance, dtype=float)
    if x.ndim != 1 or P.shape != (x.size, x.size) or x.size == 0:
        raise ValueError("state and covariance dimensions mismatch")
    if not np.isfinite(x).all() or not np.isfinite(P).all():
        raise ValueError("state and covariance must be finite")
    if not np.allclose(P, P.T, atol=1e-10, rtol=1e-10):
        raise ValueError("covariance must be symmetric")
    if np.linalg.eigvalsh(P).min() < -1e-10:
        raise ValueError("covariance must be positive semidefinite")
    return x, P


def predict(
    state: np.ndarray, covariance: np.ndarray, A: np.ndarray, Q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x, P = _check_prior(state, covariance)
    A = np.asarray(A, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if A.shape != P.shape or Q.shape != P.shape:
        raise ValueError("prediction matrix dimensions mismatch")
    if not np.isfinite(A).all() or not np.isfinite(Q).all():
        raise ValueError("prediction matrices must be finite")
    next_x = A @ x
    next_P = A @ P @ A.T + Q
    next_P = (next_P + next_P.T) * 0.5
    if not np.isfinite(next_x).all() or not np.isfinite(next_P).all():
        raise ValueError("non-finite state prediction")
    return next_x, next_P


def update(
    state: np.ndarray,
    covariance: np.ndarray,
    H: np.ndarray,
    R: np.ndarray,
    observations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Update selected sensor rows; empty H represents a causal idle step."""
    x, P = _check_prior(state, covariance)
    H = np.asarray(H, dtype=float)
    R = np.asarray(R, dtype=float)
    z = np.asarray(observations, dtype=float)
    if H.ndim != 2 or H.shape[1] != len(x) or R.shape != (len(H), len(H)) or z.shape != (len(H),):
        raise ValueError("observation dimensions mismatch")
    if not np.isfinite(H).all() or not np.isfinite(R).all() or not np.isfinite(z).all():
        raise ValueError("measurement model and observations must be finite")
    if len(H) == 0:
        return x.copy(), P.copy()
    if not np.allclose(R, R.T, rtol=1e-12, atol=1e-12) or np.linalg.eigvalsh(R).min() <= 0:
        raise ValueError("measurement covariance must be positive definite")
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    corrected_x = x + K @ (z - H @ x)
    correction = np.eye(len(x)) - K @ H
    corrected_P = correction @ P @ correction.T + K @ R @ K.T
    corrected_P = (corrected_P + corrected_P.T) * 0.5
    if not np.isfinite(corrected_x).all() or not np.isfinite(corrected_P).all():
        raise ValueError("non-finite Kalman update")
    return corrected_x, corrected_P


def forecast_posterior_covariance(
    covariance: np.ndarray, H: np.ndarray, R: np.ndarray
) -> np.ndarray:
    """Measurement-independent posterior covariance for scheduling decisions."""
    P = np.asarray(covariance, dtype=float)
    dummy = np.zeros(P.shape[0], dtype=float)
    observations = np.zeros(len(H), dtype=float)
    return update(dummy, P, H, R, observations)[1]
