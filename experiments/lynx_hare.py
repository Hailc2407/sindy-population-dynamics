"""Experiment 4: Lotka-Volterra fits to the Hudson's Bay lynx-hare pelts, 1900-1920.

Run experiments/lynx_hare_data.py first.
Output: results/lynx_hare/{summary.json, fits.png}
"""
import common

import numpy as np

from sindypop.dynamics import periodic_orbit, simulate
from sindypop.library import polynomial
from sindypop.lotka_volterra import LotkaVolterra
from sindypop.lynx_hare import LV_LIBRARY, PeltSeries, local_maxima, sindy_fit, trajectory_fit
from sindypop.plotting import pelt_figure

DEGREE2_THRESHOLD = 0.02


def period(model: LotkaVolterra, z0) -> float:
    """Period of the closed Lotka-Volterra orbit through z0 (upward crossings of x = gamma/delta)."""
    return periodic_orbit(model.rhs, z0, (0, model.equilibrium()[0]), transient=0.0, horizon=200.0,
                          rel_tol=1e-6).period


def describe(model: LotkaVolterra, z0, rms: float) -> dict:
    return {"alpha": round(model.alpha, 4), "beta": round(model.beta, 5), "gamma": round(model.gamma, 4),
            "delta": round(model.delta, 5), "initial_state": [round(float(v), 3) for v in z0],
            "rms_residual": round(rms, 3), "period": round(period(model, z0), 3),
            "linearised_period": round(model.linear_period(), 3),
            "equilibrium": [round(float(v), 2) for v in model.equilibrium()]}


def main() -> None:
    out = common.output_dir("lynx_hare")
    data = PeltSeries.load(common.DATA / "lynx_hare.csv")
    t = data.year - data.year[0]
    learned, Z = sindy_fit(data)
    sindy = LotkaVolterra.from_coefficients(LV_LIBRARY, learned.coefficients)
    sindy_rms = float(np.sqrt(np.mean((simulate(sindy.rhs, Z[0], t) - data.states) ** 2)))
    lsq, z0, lsq_rms = trajectory_fit(data, sindy)
    degree2, _ = sindy_fit(data, polynomial(("x", "y"), 2), DEGREE2_THRESHOLD)
    summary = {
        "sindy": describe(sindy, Z[0], sindy_rms),
        "trajectory_least_squares": describe(lsq, z0, lsq_rms),
        "sindy_degree2": {"threshold": DEGREE2_THRESHOLD, "equations": degree2.equations()},
        "observed_maxima": {"hare": local_maxima(data.year, data.hare).astype(int).tolist(),
                            "lynx": local_maxima(data.year, data.lynx).astype(int).tolist()},
    }
    common.write_json(out / "summary.json", summary)
    fine = np.linspace(0.0, t[-1], 401)
    pelt_figure(data.year, data.states, {
        "SINDy (spline derivatives)": (data.year[0] + fine, simulate(sindy.rhs, Z[0], fine)),
        "trajectory least squares": (data.year[0] + fine, simulate(lsq.rhs, z0, fine)),
    }, out / "fits.png")
    print(common.json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
