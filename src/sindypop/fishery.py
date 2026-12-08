"""Open-access fishery with effort dynamics (Gordon 1954; Smith 1968).

    x' = r x (1 - x/K) - q E x,      E' = eta E (p q x - c),

with stock x, effort E, intrinsic growth r, carrying capacity K, catchability q, price p, unit
cost of effort c and entry/exit rate eta. Gordon, J. Polit. Econ. 62(2), 124-142 (1954),
doi:10.1086/257497; V. L. Smith, Am. Econ. Rev. 58(3), 409-431 (1968).

Bionomic equilibrium: x* = c/(p q), E* = (r/q)(1 - x*/K), positive iff c < p q K. The Jacobian
there is [[-r x*/K, -q x*], [eta p q E*, 0]], so trace = -r x*/K < 0 and det = eta p q^2 x* E* > 0:
the equilibrium is always locally asymptotically stable (a focus when trace^2 < 4 det).
From data only r, r/K, q, eta c and eta p q are identifiable, not p, c and eta separately.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .derivatives import METHODS, add_noise
from .dynamics import simulate
from .library import Library, polynomial
from .models import coefficient_matrix
from .sindy import SparseModel, fit


@dataclass(frozen=True)
class OpenAccessFishery:
    r: float = 0.8
    K: float = 1.0
    q: float = 0.5
    p: float = 2.0
    c: float = 0.5
    eta: float = 1.0

    def rhs(self, t, z):
        x, E = z
        return np.array([self.r * x * (1 - x / self.K) - self.q * E * x, self.eta * E * (self.p * self.q * x - self.c)])

    def equilibrium(self) -> np.ndarray:
        """Bionomic equilibrium (c/(p q), (r/q)(1 - c/(p q K)))."""
        x = self.c / (self.p * self.q)
        return np.array([x, self.r / self.q * (1 - x / self.K)])

    def jacobian(self, z) -> np.ndarray:
        x, E = z
        return np.array([[self.r * (1 - 2 * x / self.K) - self.q * E, -self.q * x],
                         [self.eta * self.p * self.q * E, self.eta * (self.p * self.q * x - self.c)]])

    def equilibrium_jacobian(self) -> np.ndarray:
        """Closed form [[-r x*/K, -q x*], [eta p q E*, 0]] at the bionomic equilibrium."""
        x, E = self.equilibrium()
        return np.array([[-self.r * x / self.K, -self.q * x], [self.eta * self.p * self.q * E, 0.0]])

    def coefficients(self, library: Library) -> np.ndarray:
        return coefficient_matrix(library, [{"x": self.r, "x^2": -self.r / self.K, "x E": -self.q},
                                            {"E": -self.eta * self.c, "x E": self.eta * self.p * self.q}])


def identify(model: OpenAccessFishery, x0, horizon: float, dt: float, noise: float, method: str, seed: int,
             threshold: float) -> tuple[SparseModel, dict]:
    """SINDy fit of one noisy trajectory and comparison of the learned bionomic equilibrium.

    Library: monomials of degree <= 2 in (x, E). The learned equilibrium is the Newton zero of the
    learned vector field started from the last smoothed sample (no knowledge of the true one); its
    Jacobian is computed by complex-step differentiation. Errors are relative Euclidean errors of the
    equilibrium and the largest distance between corresponding eigenvalues.
    """
    t = np.arange(0.0, horizon + dt / 2, dt)
    X = add_noise(simulate(model.rhs, x0, t), noise, np.random.default_rng(seed))
    Z, dZ = METHODS[method](t, X)
    library = polynomial(("x", "E"), 2)
    learned = fit(library, Z, dZ, threshold)
    true_eq, true_eig = model.equilibrium(), _sorted_eigenvalues(model.equilibrium_jacobian())
    try:
        eq = learned.equilibrium(Z[-len(Z) // 4:].mean(axis=0))
        eig = _sorted_eigenvalues(learned.jacobian(eq))
    except (RuntimeError, np.linalg.LinAlgError):
        eq, eig = np.full(2, np.inf), np.full(2, np.inf)
    return learned, {
        "support": bool(np.array_equal(learned.support, model.coefficients(library) != 0)),
        "x_star": float(eq[0]), "E_star": float(eq[1]),
        "equilibrium_error": float(np.linalg.norm(eq - true_eq) / np.linalg.norm(true_eq)),
        "eigenvalue_error": float(np.max(np.abs(eig - true_eig))),
        "stable_focus": bool(np.all(eig.real < 0) and np.all(eig.imag != 0)),
    }


def _sorted_eigenvalues(J: np.ndarray) -> np.ndarray:
    lam = np.linalg.eigvals(J)
    return lam[np.lexsort((lam.imag, lam.real))]
