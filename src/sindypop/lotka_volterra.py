"""Lotka-Volterra predator-prey model x' = alpha x - beta x y, y' = delta x y - gamma y.

Lotka (1925); Volterra, Nature 118, 558-560 (1926), doi:10.1038/118558a0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .derivatives import METHODS, add_noise
from .dynamics import simulate
from .library import Library, polynomial
from .models import coefficient_matrix
from .sindy import fit


@dataclass(frozen=True)
class LotkaVolterra:
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.75
    delta: float = 0.25

    def rhs(self, t, z):
        x, y = z
        return np.array([self.alpha * x - self.beta * x * y, self.delta * x * y - self.gamma * y])

    def equilibrium(self) -> np.ndarray:
        """Coexistence equilibrium (gamma/delta, alpha/beta)."""
        return np.array([self.gamma / self.delta, self.alpha / self.beta])

    def jacobian(self, z) -> np.ndarray:
        x, y = z
        return np.array([[self.alpha - self.beta * y, -self.beta * x], [self.delta * y, self.delta * x - self.gamma]])

    def linear_period(self) -> float:
        """2 pi / sqrt(alpha gamma): period of the linearisation at the coexistence equilibrium (a centre)."""
        return 2 * np.pi / np.sqrt(self.alpha * self.gamma)

    def coefficients(self, library: Library) -> np.ndarray:
        return coefficient_matrix(library, [{"x": self.alpha, "x y": -self.beta},
                                            {"y": -self.gamma, "x y": self.delta}])

    @classmethod
    def from_coefficients(cls, library: Library, xi: np.ndarray) -> LotkaVolterra:
        """Read alpha, beta, gamma, delta off a coefficient matrix in a library containing x, y and x y."""
        i = {n: library.names.index(n) for n in ("x", "y", "x y")}
        return cls(xi[i["x"], 0], -xi[i["x y"], 0], -xi[i["y"], 1], xi[i["x y"], 1])


def recovery_trial(model: LotkaVolterra, x0, horizon: float, dt: float, noise: float, method: str, seed: int,
                   threshold: float) -> dict:
    """One SINDy fit on a noisy sampled trajectory; returns support recovery and coefficient error.

    Library: monomials of degree <= 2 in (x, y). Noise: :func:`sindypop.derivatives.add_noise` with
    the generator ``default_rng(seed)``. The coefficient error is ||Xi - Xi_true||_F / ||Xi_true||_F.
    """
    t = np.arange(0.0, horizon + dt / 2, dt)
    X = add_noise(simulate(model.rhs, x0, t), noise, np.random.default_rng(seed))
    Z, dZ = METHODS[method](t, X)
    library = polynomial(("x", "y"), 2)
    learned = fit(library, Z, dZ, threshold)
    true = model.coefficients(library)
    return {"support": bool(np.array_equal(learned.support, true != 0)),
            "error": float(np.linalg.norm(learned.coefficients - true) / np.linalg.norm(true))}
