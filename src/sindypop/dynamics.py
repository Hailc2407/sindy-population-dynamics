"""Simulation, periodic orbits and Hopf thresholds of planar vector fields."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .sindy import SparseModel

RTOL, ATOL = 1e-10, 1e-12
VectorField = Callable[[float, np.ndarray], np.ndarray]


def simulate(f: VectorField, x0, t: np.ndarray, bound: float = 1e6) -> np.ndarray:
    """Solution of x' = f(t, x), x(t[0]) = x0, at the times t (DOP853, rtol 1e-10, atol 1e-12).

    Rows after a blow-up (|x| > ``bound``) or an integration failure are NaN.
    """
    def escape(_, x):
        return bound - np.max(np.abs(x))
    escape.terminal = True
    sol = solve_ivp(f, (t[0], t[-1]), np.asarray(x0, float), method="DOP853", t_eval=t, rtol=RTOL, atol=ATOL,
                    events=escape)
    out = np.full((t.size, len(x0)), np.nan)
    out[:sol.y.shape[1]] = sol.y.T
    return out


@dataclass(frozen=True)
class PeriodicOrbit:
    period: float
    orbit: np.ndarray
    amplitude: np.ndarray


def periodic_orbit(f: VectorField, x0, section: tuple[int, float], transient: float, horizon: float,
                   points: int = 600, rel_tol: float = 1e-3) -> PeriodicOrbit | None:
    """Attracting (or, for a centre, neutral) periodic orbit reached from x0, or None.

    After discarding ``transient`` time units, the orbit is located by the upward crossings of the
    section x_i = c (``section = (i, c)``), found by event location on the dense output. The period
    is the time between the last two crossings. None is returned when fewer than three crossings
    occur in ``horizon`` or when the peak-to-peak amplitude of the last two turns differs by more
    than ``rel_tol`` (a spiral towards an equilibrium).
    """
    i, c = section
    x = np.asarray(x0, float)
    if transient > 0:
        x = solve_ivp(f, (0, transient), x, method="DOP853", rtol=RTOL, atol=ATOL).y[:, -1]

    def crossing(_, z):
        return z[i] - c
    crossing.direction = 1
    sol = solve_ivp(f, (0, horizon), x, method="DOP853", rtol=RTOL, atol=ATOL, events=crossing, dense_output=True)
    times = sol.t_events[0]
    if not sol.success or times.size < 3:
        return None
    turns = [sol.sol(np.linspace(a, b, points)).T for a, b in ((times[-3], times[-2]), (times[-2], times[-1]))]
    amp = [z.max(axis=0) - z.min(axis=0) for z in turns]
    if np.max(np.abs(amp[1] - amp[0]) / np.maximum(amp[1], 1e-300)) > rel_tol:
        return None
    return PeriodicOrbit(times[-1] - times[-2], turns[1], amp[1])


def equilibrium_branch(model: SparseModel, guess, params: np.ndarray) -> np.ndarray:
    """Equilibria of a model with one parameter, continued along ``params`` by Newton's method."""
    branch, x = [], np.asarray(guess, float)
    for mu in params:
        x = model.equilibrium(x, (mu,))
        branch.append(x)
    return np.array(branch)


def hopf_threshold(model: SparseModel, guess, K_grid: np.ndarray) -> float | None:
    """Carrying capacity K at which the trace of the Jacobian at the equilibrium vanishes with det > 0.

    The model's parameter is kappa = 1/K. The equilibrium found from ``guess`` at K_grid[0] is
    continued along the grid; the first sign change of the trace is refined with Brent's method.
    Returns None when the trace does not change sign on the grid.
    """
    branch = equilibrium_branch(model, guess, 1.0 / K_grid)
    trace = np.array([np.trace(model.jacobian(x, (1.0 / K,))) for x, K in zip(branch, K_grid)])
    change = np.flatnonzero(np.sign(trace[:-1]) != np.sign(trace[1:]))
    if change.size == 0:
        return None
    j = change[0]

    def tr(K):
        x = model.equilibrium(branch[j], (1.0 / K,))
        return np.trace(model.jacobian(x, (1.0 / K,)))

    K_h = brentq(tr, K_grid[j], K_grid[j + 1], xtol=1e-12, rtol=1e-12)
    x = model.equilibrium(branch[j], (1.0 / K_h,))
    if np.linalg.det(model.jacobian(x, (1.0 / K_h,))) <= 0:
        return None
    return K_h
