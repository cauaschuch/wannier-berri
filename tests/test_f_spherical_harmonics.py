"""Regression tests for the seven real f-orbital AMN projectors."""
import numpy as np
from numpy.polynomial.legendre import leggauss

from wannierberri.symmetry.orbitals import SphericalHarmonics, orbitals_sets_dic


def test_real_f_harmonics_orthonormal():
    # Gaussian quadrature in cos(theta), uniform quadrature in phi.
    u, w = leggauss(24)
    nphi = 48
    phi = 2 * np.pi * np.arange(nphi) / nphi
    costheta = np.repeat(u, nphi)
    azimuth = np.tile(phi, len(u))
    weights = np.repeat(w, nphi) * (2 * np.pi / nphi)

    sph = SphericalHarmonics(costheta=costheta, phi=azimuth)
    orbital_names = orbitals_sets_dic["f"]
    assert len(orbital_names) == 7
    Y = np.column_stack([sph(name) for name in orbital_names])
    assert np.isfinite(Y).all()
    gram = Y.T @ (weights[:, None] * Y)
    np.testing.assert_allclose(gram, np.eye(7), atol=1e-12)


def test_real_f_harmonics_inversion_parity():
    # Under inversion: cos(theta) -> -cos(theta); phi -> phi + pi.
    costheta = np.array([-0.77, -0.2, 0.13, 0.65])
    phi = np.array([0.24, 1.21, 2.14, 5.03])
    direct = SphericalHarmonics(costheta=costheta, phi=phi)
    inverted = SphericalHarmonics(costheta=-costheta, phi=phi + np.pi)
    for name in orbitals_sets_dic["f"]:
        np.testing.assert_allclose(inverted(name), -direct(name), atol=1e-13)
