"""Rerun the cheap parts of the experiments and compare with reference_results/.

Values are compared as the rounded strings written by the experiment scripts.
"""
import fishery
import lotka_volterra
import lynx_hare
import numpy as np
import pytest
import rosenzweig_macarthur
from reference import PELTS, reference_json, reference_table, requires_pelts

from sindypop.lotka_volterra import recovery_trial


@pytest.mark.parametrize("method", ["finite difference", "Savitzky-Golay", "smoothing spline"])
@pytest.mark.parametrize("dt, noise", [(0.1, 0.05), (0.5, 0.02)])
def test_lotka_volterra_cells(dt, noise, method):
    E = lotka_volterra
    runs = [recovery_trial(E.MODEL, E.X0, E.HORIZON, dt, noise, method, s, E.THRESHOLD) for s in E.SEEDS]
    row = next(r for r in reference_table("lotka_volterra_grid.csv")
               if float(r["dt"]) == dt and float(r["noise"]) == noise and r["method"] == method)
    assert f"{np.mean([r['support'] for r in runs]):.2f}" == row["support_rate"]
    assert f"{np.median([r['error'] for r in runs]):.3e}" == row["median_error"]


def test_fishery_example():
    E = fishery
    learned, result = E.identify(E.MODEL, E.X0, E.HORIZON, E.DT, E.EXAMPLE["noise"], E.EXAMPLE["method"],
                                 E.EXAMPLE["seed"], E.THRESHOLD)
    ref = reference_json("fishery_example.json")
    assert learned.equations() == ref["example"]["equations"]
    assert [round(result["x_star"], 6), round(result["E_star"], 6)] == ref["example"]["equilibrium"]
    assert E.MODEL.equilibrium().round(10).tolist() == ref["true"]["equilibrium"]


def test_fishery_noise_row():
    E = fishery
    runs = [E.identify(E.MODEL, E.X0, E.HORIZON, E.DT, 0.02, "smoothing spline", s, E.THRESHOLD)[1] for s in E.SEEDS]
    row = next(r for r in reference_table("fishery_noise.csv")
               if float(r["noise"]) == 0.02 and r["method"] == "smoothing spline")
    assert f"{np.mean([r['support'] for r in runs]):.2f}" == row["support_rate"]
    assert f"{np.median([r['equilibrium_error'] for r in runs]):.2e}" == row["median_equilibrium_error"]
    assert f"{np.median([r['eigenvalue_error'] for r in runs]):.2e}" == row["median_eigenvalue_error"]


@pytest.mark.parametrize("design, noise, seed", [("below", 0.02, 0), ("straddling", 0.05, 3)])
def test_rosenzweig_macarthur_runs(design, noise, seed):
    E = rosenzweig_macarthur
    rational, h, poly = E.fit_models(design, noise, seed)
    row = next(r for r in reference_table("rosenzweig_macarthur_runs.csv")
               if r["design"] == design and float(r["noise"]) == noise and int(r["seed"]) == seed)
    assert f"{h:.4f}" == row["h"]
    assert str(bool(np.array_equal(rational.support, E.TRUE_SUPPORT))) == row["rational_support"]
    assert E.fmt(E.learned_hopf(rational)) == row["rational_K_H"]
    assert str(int(poly.support.sum())) == row["polynomial_terms"]
    assert E.fmt(E.learned_hopf(poly)) == row["polynomial_K_H"]


@requires_pelts
def test_lynx_hare():
    from sindypop.lotka_volterra import LotkaVolterra
    from sindypop.lynx_hare import LV_LIBRARY, PeltSeries, sindy_fit, trajectory_fit

    data = PeltSeries.load(PELTS)
    ref = reference_json("lynx_hare.json")
    learned, Z = sindy_fit(data)
    sindy = LotkaVolterra.from_coefficients(LV_LIBRARY, learned.coefficients)
    lsq, z0, rms = trajectory_fit(data, sindy)
    computed = lynx_hare.describe(lsq, z0, rms)
    assert computed == ref["trajectory_least_squares"]
    assert {k: v for k, v in lynx_hare.describe(sindy, Z[0], 0.0).items() if k != "rms_residual"} == \
        {k: v for k, v in ref["sindy"].items() if k != "rms_residual"}
