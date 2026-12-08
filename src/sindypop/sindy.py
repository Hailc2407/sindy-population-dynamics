"""Sparse identification of nonlinear dynamics (SINDy).

Brunton, Proctor and Kutz, PNAS 113(15), 3932-3937 (2016), doi:10.1073/pnas.1517384113.
The model is dx/dt = Xi^T Theta(x, mu), with Xi found by sequentially thresholded least
squares (STLSQ). Parameters mu (here 1/K) are appended to the state as variables with zero
time derivative, as in Section "Bifurcation parameters" of that paper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .library import Library

COMPLEX_STEP = 1e-30


def lstsq(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(A, b, rcond=None)[0]


def stlsq(theta: np.ndarray, dx: np.ndarray, threshold, max_iter: int = 10) -> np.ndarray:
    """Sequentially thresholded least squares (Brunton et al. 2016, Code 1).

    Starting from the least-squares solution of ``theta @ Xi = dx``, coefficients with
    ``|Xi| < threshold`` are set to zero and the remaining ones are refitted by least squares,
    column by column, until the support stops changing (at most ``max_iter`` times).
    ``threshold`` is a scalar or one value per column of ``dx``.
    """
    theta, dx = np.asarray(theta, float), np.asarray(dx, float)
    squeeze = dx.ndim == 1
    dx = dx.reshape(len(dx), -1)
    threshold = np.broadcast_to(np.asarray(threshold, float), (dx.shape[1],))
    xi = lstsq(theta, dx)
    small = np.abs(xi) < threshold
    for _ in range(max_iter):
        xi[small] = 0.0
        for k in range(dx.shape[1]):
            big = ~small[:, k]
            if big.any():
                xi[big, k] = lstsq(theta[:, big], dx[:, k])
        new_small = (np.abs(xi) < threshold) | small
        if np.array_equal(new_small, small):
            break
        small = new_small
    xi[small] = 0.0
    return xi[:, 0] if squeeze else xi


@dataclass
class SparseModel:
    """dx/dt = Xi^T Theta(x, mu) for the states ``library.variables[:n]`` and parameters after them."""

    library: Library
    n_states: int
    coefficients: np.ndarray

    @property
    def states(self) -> tuple[str, ...]:
        return self.library.variables[:self.n_states]

    @property
    def support(self) -> np.ndarray:
        return self.coefficients != 0

    def rhs(self, x: np.ndarray, params=()) -> np.ndarray:
        """Right-hand side at one state (shape (n,)) or many states (shape (N, n))."""
        x = np.asarray(x)
        single = x.ndim == 1
        X = np.atleast_2d(x)
        P = np.broadcast_to(np.asarray(params, dtype=X.dtype), (X.shape[0], len(params)))
        out = self.library(np.hstack([X, P])) @ self.coefficients
        return out[0] if single else out

    def vector_field(self, params=()):
        """The function f(t, x) for :func:`scipy.integrate.solve_ivp`."""
        return lambda t, x: self.rhs(x, params)

    def jacobian(self, x: np.ndarray, params=()) -> np.ndarray:
        """Jacobian of the right-hand side by complex-step differentiation (Squire and Trapp 1998).

        Exact up to rounding for the analytic terms of :mod:`sindypop.library`.
        """
        x = np.asarray(x, float)
        steps = x + 1j * COMPLEX_STEP * np.eye(x.size)
        return (self.rhs(steps, np.asarray(params, complex)).imag / COMPLEX_STEP).T

    def equilibrium(self, guess: np.ndarray, params=(), tol: float = 1e-13, max_iter: int = 100) -> np.ndarray:
        """Zero of the right-hand side by Newton's method from ``guess``; raises if it does not converge."""
        x = np.asarray(guess, float).copy()
        for _ in range(max_iter):
            step = np.linalg.solve(self.jacobian(x, params), self.rhs(x, params))
            x -= step
            if np.linalg.norm(step) <= tol * max(1.0, np.linalg.norm(x)):
                return x
        raise RuntimeError("Newton's method did not converge")

    def equations(self, precision: int = 4) -> list[str]:
        lines = []
        for k, state in enumerate(self.states):
            terms = [f"{c:+.{precision}g}" + ("" if name == "1" else f" {name}")
                     for c, name in zip(self.coefficients[:, k], self.library.names) if c != 0]
            lines.append(f"{state}' = " + (" ".join(terms) if terms else "0"))
        return lines


def fit(library: Library, Z: np.ndarray, dX: np.ndarray, threshold, max_iter: int = 10) -> SparseModel:
    """SINDy fit of the states' derivatives ``dX`` (N, n) on Theta(Z), where Z = [states, parameters]."""
    dX = np.atleast_2d(dX)
    return SparseModel(library, dX.shape[1], stlsq(library(Z), dX, threshold, max_iter))
