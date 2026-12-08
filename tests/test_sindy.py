"""Library, STLSQ, derivative estimates and complex-step Jacobians."""
import numpy as np
import pytest

from sindypop.derivatives import finite_difference, savitzky_golay, smoothing_spline
from sindypop.dynamics import simulate
from sindypop.library import holling_type2, polynomial
from sindypop.lotka_volterra import LotkaVolterra
from sindypop.rosenzweig_macarthur import RosenzweigMacArthur, rational_library
from sindypop.sindy import SparseModel, fit, stlsq


def lv_data(noise=0.0, seed=0):
    model = LotkaVolterra()
    t = np.arange(0.0, 30.0 + 1e-9, 0.05)
    X = simulate(model.rhs, (6.0, 2.0), t)
    dX = np.array([model.rhs(0, x) for x in X])
    rng = np.random.default_rng(seed)
    return model, t, X + noise * rng.standard_normal(X.shape), dX


def test_polynomial_library_order():
    assert polynomial(("x", "y"), 2).names == ["1", "x", "y", "x^2", "x y", "y^2"]
    lib = polynomial(("x", "y", "k"), 1, over=("x", "y"))
    assert (lib + lib.times("k")).names == ["1", "x", "y", "k", "k x", "k y"]
    Z = np.array([[2.0, 3.0, 0.5]])
    assert np.allclose((lib + lib.times("k"))(Z), [[1, 2, 3, 0.5, 1, 1.5]])
    assert holling_type2(("x", "y"), "x", "y", 1.0).func(np.array([[1.0, 2.0]]))[0] == 1.0


def test_stlsq_exact_derivatives():
    model, _, X, dX = lv_data()
    lib = polynomial(("x", "y"), 3)
    learned = fit(lib, X, dX, 0.1)
    assert np.array_equal(learned.support, model.coefficients(lib) != 0)
    assert np.allclose(learned.coefficients, model.coefficients(lib), atol=1e-12)


def test_stlsq_matches_pysindy():
    ps = pytest.importorskip("pysindy")
    _, t, X, dX = lv_data(noise=0.05)
    theta = polynomial(("x", "y"), 2)(X)
    ours = stlsq(theta, dX, 0.1)
    opt = ps.STLSQ(threshold=0.1, alpha=0.0, max_iter=20)
    opt.fit(theta, dX)
    assert np.array_equal(ours != 0, opt.coef_.T != 0)
    assert np.allclose(ours, opt.coef_.T, rtol=1e-10, atol=1e-12)


def test_derivative_estimates():
    t = np.linspace(0.0, 10.0, 501)
    X = np.column_stack([np.sin(t), np.cos(2 * t)])
    dX = np.column_stack([np.cos(t), -2 * np.sin(2 * t)])
    assert np.abs(finite_difference(t, X)[1] - dX)[5:-5].max() < 1e-3
    assert np.abs(savitzky_golay(t, X, window=0.5)[1] - dX)[20:-20].max() < 1e-3
    noisy = X + 0.01 * np.random.default_rng(0).standard_normal(X.shape)
    assert np.abs(smoothing_spline(t, noisy)[1] - dX)[25:-25].max() < 0.1
    assert np.abs(finite_difference(t, noisy)[1] - dX).max() > 0.3


def test_complex_step_jacobian():
    rm = RosenzweigMacArthur(K=3.7)
    lib = rational_library(rm.h)
    model = SparseModel(lib, 2, rm.coefficients(lib))
    for z in ([0.7, 1.3], [2.0, 0.4], list(rm.equilibrium())):
        assert np.allclose(model.rhs(np.array(z), (1 / rm.K,)), rm.rhs(0, z), rtol=1e-14, atol=1e-15)
        assert np.allclose(model.jacobian(np.array(z), (1 / rm.K,)), rm.jacobian(z), rtol=1e-13, atol=1e-15)
    assert np.allclose(model.equilibrium([1.2, 1.2], (1 / rm.K,)), rm.equilibrium(), atol=1e-13)
