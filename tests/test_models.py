"""Equilibria, Jacobians and the Hopf condition of the models, checked against closed forms."""
import numpy as np
import pytest

from sindypop.dynamics import hopf_threshold, periodic_orbit
from sindypop.fishery import OpenAccessFishery
from sindypop.lotka_volterra import LotkaVolterra
from sindypop.rosenzweig_macarthur import RosenzweigMacArthur, rational_library
from sindypop.sindy import SparseModel


def complex_step_jacobian(rhs, z):
    z = np.asarray(z, float)
    return np.array([rhs(0, z + 1e-30j * e).imag / 1e-30 for e in np.eye(z.size)]).T


def random_fisheries(n=20):
    rng = np.random.default_rng(1)
    for _ in range(n):
        r, K, q, p, eta = rng.uniform(0.2, 2.0, 5)
        yield OpenAccessFishery(r, K, q, p, c=rng.uniform(0.05, 0.95) * p * q * K, eta=eta)


def random_rm(n=20):
    rng = np.random.default_rng(2)
    for _ in range(n):
        r, a, h, d = rng.uniform(0.3, 2.0, 4)
        b = d * h * rng.uniform(1.2, 4.0)
        yield RosenzweigMacArthur(K=1.0, r=r, a=a, h=h, b=b, d=d)


def test_lotka_volterra():
    m = LotkaVolterra()
    z = m.equilibrium()
    assert np.allclose(m.rhs(0, z), 0, atol=1e-15)
    J = m.jacobian(z)
    assert np.allclose(J, complex_step_jacobian(m.rhs, z), atol=1e-14)
    assert np.allclose(np.linalg.eigvals(J), [1j * np.sqrt(m.alpha * m.gamma), -1j * np.sqrt(m.alpha * m.gamma)])


def test_fishery_bionomic_equilibrium():
    for m in random_fisheries():
        x, E = m.equilibrium()
        assert x == pytest.approx(m.c / (m.p * m.q)) and E > 0
        assert np.allclose(m.rhs(0, (x, E)), 0, atol=1e-14)
        J = m.equilibrium_jacobian()
        assert np.allclose(J, m.jacobian((x, E)), atol=1e-14)
        assert np.allclose(J, complex_step_jacobian(m.rhs, (x, E)), atol=1e-14)
        assert np.trace(J) == pytest.approx(-m.r * x / m.K)
        assert np.linalg.det(J) == pytest.approx(m.eta * m.p * m.q ** 2 * x * E)
        assert np.all(np.linalg.eigvals(J).real < 0)


def test_rosenzweig_macarthur_hopf_condition():
    for base in random_rm():
        K_H = base.hopf_threshold()
        x_star = base.d / (base.b - base.d * base.h)
        assert K_H == pytest.approx(2 * x_star + 1 / base.h)
        for K in (0.8 * K_H + 0.2 * x_star, K_H, 1.5 * K_H):
            m = base.at(K)
            z = m.equilibrium()
            assert np.allclose(m.rhs(0, z), 0, atol=1e-13)
            J = m.equilibrium_jacobian()
            assert np.allclose(J, m.jacobian(z), atol=1e-13)
            assert np.allclose(J, complex_step_jacobian(m.rhs, z), atol=1e-13)
            assert np.linalg.det(J) > 0
        assert np.trace(base.at(K_H).equilibrium_jacobian()) == pytest.approx(0, abs=1e-13)
        below, above = base.at(0.95 * K_H), base.at(1.05 * K_H)
        assert np.trace(below.equilibrium_jacobian()) < 0 < np.trace(above.equilibrium_jacobian())
        eps = 1e-6
        slope = (np.trace(base.at(K_H + eps).equilibrium_jacobian())
                 - np.trace(base.at(K_H - eps).equilibrium_jacobian())) / (2 * eps)
        assert slope == pytest.approx(base.r * base.h * x_star / (K_H * (1 + base.h * x_star)), rel=1e-6)


def test_hopf_threshold_of_library_model():
    m = RosenzweigMacArthur()
    lib = rational_library(m.h)
    K_H = hopf_threshold(SparseModel(lib, 2, m.coefficients(lib)), (1.0, 1.0), np.linspace(1.5, 8.0, 131))
    assert K_H == pytest.approx(m.hopf_threshold(), abs=1e-10)


def test_supercritical_onset():
    """A stable cycle exists just above K_H, none just below, and amplitude^2 grows linearly in K - K_H."""
    m = RosenzweigMacArthur()
    K_H = m.hopf_threshold()
    z = m.at(K_H - 0.2).equilibrium()
    assert periodic_orbit(m.at(K_H - 0.2).rhs, z + [0.3, 0], (0, z[0]), 600.0, 200.0) is None
    amplitudes = []
    for dK in (0.1, 0.2):
        z = m.at(K_H + dK).equilibrium()
        orbit = periodic_orbit(m.at(K_H + dK).rhs, z + [0.3, 0], (0, z[0]), 1500.0, 200.0)
        assert orbit is not None
        amplitudes.append(orbit.amplitude[0])
    assert (amplitudes[1] / amplitudes[0]) ** 2 == pytest.approx(2.0, rel=0.15)
