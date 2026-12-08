"""Hudson's Bay Company lynx and snowshoe hare pelts, 1900-1920 (thousands of pelts per year).

The 21 annual values are the file ``knitr/lotka-volterra/hudson-bay-lynx-hare.csv`` of the Stan
``example-models`` repository (Carpenter's Lotka-Volterra case study), which cites P. Howard,
*Modeling basics*, lecture notes for Math 442, Texas A&M University (2009).
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .derivatives import smoothing_spline
from .dynamics import simulate
from .library import Library, monomial
from .lotka_volterra import LotkaVolterra
from .sindy import fit

COMMIT = "d52cde56962939abfcc522e3b795e0b7de4813b9"
URL = (f"https://raw.githubusercontent.com/stan-dev/example-models/{COMMIT}/"
       "knitr/lotka-volterra/hudson-bay-lynx-hare.csv")
RAW_SHA256 = "66d3b24d30221a5654ab48cc461ea1d3f725f8f5719016f702cfb56610b4ee63"


@dataclass(frozen=True)
class PeltSeries:
    year: np.ndarray
    hare: np.ndarray
    lynx: np.ndarray

    @property
    def states(self) -> np.ndarray:
        """Columns (hare, lynx): prey x and predator y."""
        return np.column_stack([self.hare, self.lynx])

    def save(self, path: Path) -> None:
        np.savetxt(path, np.column_stack([self.year, self.hare, self.lynx]), fmt=["%d", "%.1f", "%.1f"],
                   delimiter=",", header="year,hare,lynx", comments="")

    @classmethod
    def load(cls, path: Path) -> PeltSeries:
        a = np.loadtxt(path, delimiter=",", skiprows=1)
        return cls(a[:, 0], a[:, 1], a[:, 2])


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(raw_dir: Path) -> Path:
    """Fetch the CSV at the pinned commit and check its SHA-256."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "hudson-bay-lynx-hare.csv"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            path.write_bytes(response.read())
    digest = sha256(path)
    if digest != RAW_SHA256:
        raise ValueError(f"{path.name}: SHA-256 {digest} differs from {RAW_SHA256}")
    return path


def parse(raw: Path) -> PeltSeries:
    """Read the raw file (two comment lines, then ``Year, Lynx, Hare``)."""
    a = np.loadtxt(raw, delimiter=",", comments="#", skiprows=3)
    return PeltSeries(a[:, 0], a[:, 2], a[:, 1])


def trajectory_fit(data: PeltSeries, start: LotkaVolterra) -> tuple[LotkaVolterra, np.ndarray, float]:
    """Least-squares fit of the Lotka-Volterra trajectory to the pelt counts.

    Minimises sum_n |z(t_n; theta, z0) - data_n|^2 over theta = (alpha, beta, gamma, delta) and the
    initial state z0 (6 unknowns), by the trust-region reflective method of
    ``scipy.optimize.least_squares`` with positivity bounds, from ``start`` and z0 = first data point.
    Returns the fitted model, z0 and the root-mean-square residual.
    """
    t = data.year - data.year[0]
    obs = data.states

    def residual(p):
        model = LotkaVolterra(*p[:4])
        return (simulate(model.rhs, p[4:], t) - obs).ravel()

    p0 = np.array([start.alpha, start.beta, start.gamma, start.delta, *obs[0]])
    sol = least_squares(residual, p0, bounds=(1e-8, np.inf), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    return LotkaVolterra(*sol.x[:4]), sol.x[4:], rms


LV_LIBRARY = Library(("x", "y"), [monomial(("x", "y"), {"x": 1}), monomial(("x", "y"), {"y": 1}),
                                  monomial(("x", "y"), {"x": 1, "y": 1})])


def sindy_fit(data: PeltSeries, library: Library = LV_LIBRARY, threshold: float = 0.0):
    """SINDy on the pelt series with smoothing-spline (GCV) states and derivatives.

    With the default library {x, y, x y} and threshold 0 this is the least-squares fit of the
    Lotka-Volterra right-hand side to the spline derivatives. Returns (model, smoothed states).
    """
    t = data.year - data.year[0]
    Z, dZ = smoothing_spline(t, data.states)
    return fit(library, Z, dZ, threshold), Z


def local_maxima(year: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Years of strict interior local maxima of a series that exceed its mean (the major peaks)."""
    v = values[1:-1]
    i = np.flatnonzero((v > values[:-2]) & (v > values[2:]) & (v > values.mean())) + 1
    return year[i]
