"""Estimates of the states and their time derivatives from sampled, possibly noisy data.

Each method returns ``(X_hat, dX_hat)`` with the shape of ``X`` (samples along axis 0).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.signal import savgol_filter


def finite_difference(t: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Second-order central differences, second-order one-sided at the ends (``numpy.gradient``)."""
    X = np.asarray(X, float)
    return X, np.gradient(X, t, axis=0, edge_order=2)


def savitzky_golay(t: np.ndarray, X: np.ndarray, window: float, order: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Local least-squares polynomial fit of degree ``order`` (Savitzky and Golay 1964).

    ``window`` is a time span; it is converted to the nearest odd number of samples, at least
    ``order + 2``. Uniform sampling is required.
    """
    X = np.asarray(X, float)
    dt = t[1] - t[0]
    if not np.allclose(np.diff(t), dt):
        raise ValueError("Savitzky-Golay filtering needs uniform sampling")
    points = int(round(window / dt))
    points = max(points + (points % 2 == 0), order + 2 + (order % 2))
    points = min(points, X.shape[0] - (X.shape[0] % 2 == 0))
    smooth = savgol_filter(X, points, order, axis=0, mode="interp")
    deriv = savgol_filter(X, points, order, deriv=1, delta=dt, axis=0, mode="interp")
    return smooth, deriv


def smoothing_spline(t: np.ndarray, X: np.ndarray, lam: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cubic smoothing spline per component with the penalty chosen by generalized cross-validation.

    Minimises sum_i (x_i - s(t_i))^2 + lam * int s''(t)^2 dt; with ``lam=None`` the penalty minimises
    the GCV score of Craven and Wahba (1979). Implemented by ``scipy.interpolate.make_smoothing_spline``.
    """
    X = np.asarray(X, float)
    smooth, deriv = np.empty_like(X), np.empty_like(X)
    for j in range(X.shape[1]):
        spline = make_smoothing_spline(t, X[:, j], lam=lam)
        smooth[:, j], deriv[:, j] = spline(t), spline.derivative()(t)
    return smooth, deriv


METHODS = {
    "finite difference": finite_difference,
    "Savitzky-Golay": lambda t, X: savitzky_golay(t, X, window=1.0),
    "smoothing spline": smoothing_spline,
}


def add_noise(X: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    """X plus Gaussian noise with standard deviation ``level`` times the standard deviation of each column."""
    return X + level * X.std(axis=0) * rng.standard_normal(X.shape)
