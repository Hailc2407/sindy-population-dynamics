"""Rosenzweig-MacArthur predator-prey model with a Holling type II response.

    x' = r x (1 - x/K) - a x y / (1 + h x),      y' = b x y / (1 + h x) - d y.

Rosenzweig and MacArthur, Am. Nat. 97, 209-223 (1963), doi:10.1086/282272; Holling, Can.
Entomol. 91, 385-398 (1959), doi:10.4039/Ent91385-7; Rosenzweig, Science 171, 385-387 (1971),
doi:10.1126/science.171.3969.385.

Coexistence equilibrium (b > d h): x* = d/(b - d h), y* = (r/a)(1 - x*/K)(1 + h x*), positive iff
x* < K. Because y' = y (b x/(1 + h x) - d), the Jacobian there is

    J = [[x* r (h K - 1 - 2 h x*) / (K (1 + h x*)), -a x*/(1 + h x*)], [b y*/(1 + h x*)^2, 0]],

so det J = a b x* y* / (1 + h x*)^3 > 0 and the equilibrium loses stability when the trace crosses
zero, at K_H = 2 x* + 1/h (the prey isocline has its maximum at x* there). At K_H the eigenvalues
are +-i sqrt(det J) and d(trace)/dK = r h x* / (K_H (1 + h x*)) > 0, so the crossing is transversal.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize_scalar

from .derivatives import add_noise, smoothing_spline
from .dynamics import simulate
from .library import Library, holling_type2, polynomial
from .models import coefficient_matrix
from .sindy import SparseModel, fit


@dataclass(frozen=True)
class RosenzweigMacArthur:
    K: float = 4.0
    r: float = 1.0
    a: float = 1.0
    h: float = 1.0
    b: float = 0.5
    d: float = 0.25

    def at(self, K: float) -> RosenzweigMacArthur:
        return replace(self, K=K)

    def rhs(self, t, z):
        x, y = z
        g = x / (1 + self.h * x)
        return np.array([self.r * x * (1 - x / self.K) - self.a * g * y, self.b * g * y - self.d * y])

    def equilibrium(self) -> np.ndarray:
        x = self.d / (self.b - self.d * self.h)
        return np.array([x, self.r / self.a * (1 - x / self.K) * (1 + self.h * x)])

    def jacobian(self, z) -> np.ndarray:
        x, y = z
        u = 1 + self.h * x
        return np.array([[self.r * (1 - 2 * x / self.K) - self.a * y / u ** 2, -self.a * x / u],
                         [self.b * y / u ** 2, self.b * x / u - self.d]])

    def equilibrium_jacobian(self) -> np.ndarray:
        """Closed form of the Jacobian at the coexistence equilibrium (module docstring)."""
        x, y = self.equilibrium()
        u = 1 + self.h * x
        return np.array([[x * self.r * (self.h * self.K - 1 - 2 * self.h * x) / (self.K * u), -self.a * x / u],
                         [self.b * y / u ** 2, 0.0]])

    def hopf_threshold(self) -> float:
        """K_H = 2 x* + 1/h with x* = d/(b - d h)."""
        return 2 * self.d / (self.b - self.d * self.h) + 1 / self.h

    def coefficients(self, library: Library) -> np.ndarray:
        """Coefficients in a library over (x, y, k), k = 1/K, that contains x, k x^2, y and the Holling term."""
        hol = holling_type2(library.variables, "x", "y", self.h).name
        return coefficient_matrix(library, [{"x": self.r, "k x^2": -self.r, hol: -self.a},
                                            {"y": -self.d, hol: self.b}])


VARIABLES = ("x", "y", "k")


def rational_library(h: float) -> Library:
    """Monomials of degree <= 2 in (x, y), the same times k = 1/K, and x y/(1 + h x): 13 terms."""
    p = polynomial(VARIABLES, 2, over=("x", "y"))
    return p + p.times("k") + Library(VARIABLES, [holling_type2(VARIABLES, "x", "y", h)])


def polynomial_library(degree: int = 3) -> Library:
    """Monomials of degree <= ``degree`` in (x, y) and the same times k = 1/K: 20 terms for degree 3."""
    p = polynomial(VARIABLES, degree, over=("x", "y"))
    return p + p.times("k")


def training_data(model: RosenzweigMacArthur, Ks, initial_states, horizon: float, dt: float, noise: float,
                  seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Stacked (Z, dX) from one trajectory per (K, initial state), Z = [x, y, 1/K].

    Each trajectory gets noise from ``default_rng([seed, index])`` (:func:`sindypop.derivatives.add_noise`)
    and is smoothed and differentiated separately by the GCV smoothing spline.
    """
    t = np.arange(0.0, horizon + dt / 2, dt)
    Zs, dXs, index = [], [], 0
    for K in Ks:
        for x0 in initial_states:
            X = add_noise(simulate(model.at(K).rhs, x0, t), noise, np.random.default_rng([seed, index]))
            S, dS = smoothing_spline(t, X)
            Zs.append(np.column_stack([S, np.full(t.size, 1.0 / K)]))
            dXs.append(dS)
            index += 1
    return np.vstack(Zs), np.vstack(dXs)


def identify_rational(Z: np.ndarray, dX: np.ndarray, h_grid, threshold: float) -> tuple[SparseModel, float]:
    """SINDy with :func:`rational_library`, the half-saturation parameter h chosen by least residual.

    The residual sum of squares ||Theta_h(Z) Xi_h - dX||^2 of the STLSQ fit is minimised over
    ``h_grid`` and then by bounded Brent minimisation on the two adjacent grid cells (tolerance 1e-4).
    Returns the fit at the selected h and h.
    """
    def rss(h):
        library = rational_library(h)
        learned = fit(library, Z, dX, threshold)
        return float(np.sum((library(Z) @ learned.coefficients - dX) ** 2))

    h_grid = np.asarray(h_grid, float)
    i = int(np.argmin([rss(h) for h in h_grid]))
    lo, hi = h_grid[max(i - 1, 0)], h_grid[min(i + 1, h_grid.size - 1)]
    h = float(minimize_scalar(rss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4}).x)
    if rss(h_grid[i]) < rss(h):
        h = float(h_grid[i])
    return fit(rational_library(h), Z, dX, threshold), h
