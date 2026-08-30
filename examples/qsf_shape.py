"""Quasi-single-field (QSF) bispectrum template for CMB-BEST.

Shape ansatz of Chen and Wang, arXiv:0911.3380, eq. (6.1), the same
template later constrained by Planck:

    F(k1, k2, k3) = [3^{7/2} / (10 N_nu(8/27))]
                    * N_nu(8 k1 k2 k3 / kt^3)
                    / [(k1 k2 k3)^{3/2} kt^{3/2}],   kt = k1 + k2 + k3

where N_nu is the Neumann function (Bessel Y) and
nu = sqrt(9/4 - m^2/H^2) is set by the mass of the extra field,
0 <= nu <= 3/2.

At integer nu the two power-law towers of the squeezed limit degenerate
and Y_nu develops logarithmic terms. nu = 1 (m^2 = 5 H^2 / 4) is the
one such point with a non-tachyonic mass, and parameter estimation of nu
becomes critical there: see github.com/maiconburn/recoverability-criticality
(DOI 10.5281/zenodo.22156019).
"""

import numpy as np
from scipy.special import yv


def qsf_shape_function(nu, local_model=None, k_pivot=0.05):
    """Return a shape_function(k1, k2, k3) for cmbbest.Model("custom").

    The amplitude follows the f_NL convention of Chen and Wang eq. (4.15):
    the shape is normalized to match the local template at the equilateral
    configuration. Both scale as k^-6 there, so the match is k independent.
    Pass local_model=cmbbest.Model("local") to apply the normalization; if
    None, the raw ansatz normalization is used.
    """

    norm = 3.0 ** 3.5 / (10.0 * yv(nu, 8.0 / 27.0))

    def shape(k1, k2, k3):
        k1 = np.asarray(k1, dtype=float)
        k2 = np.asarray(k2, dtype=float)
        k3 = np.asarray(k3, dtype=float)
        kt = k1 + k2 + k3
        prod = k1 * k2 * k3
        arg = 8.0 * prod / kt ** 3
        # cmbbest convention: shape_function is (k1 k2 k3)^2 times the
        # reduced bispectrum, so the scale-invariant part is k independent
        # at equilateral configurations (like the built-in local shape).
        return norm * yv(nu, arg) * prod ** 0.5 / kt ** 1.5

    if local_model is None:
        return shape

    scale = (float(local_model.shape_function(k_pivot, k_pivot, k_pivot))
             / float(shape(k_pivot, k_pivot, k_pivot)))

    def shape_normalized(k1, k2, k3):
        return scale * shape(k1, k2, k3)

    return shape_normalized


def qsf_log_shape_function(local_model, nu_0=1.0, delta=0.02, k_pivot=0.05):
    """The logarithmic (Jordan) channel of the QSF template at nu = nu_0.

    At nu = 1 the two squeezed towers of the QSF shape degenerate and the
    template family develops a log(k_L/k_S) direction. To first order in
    the mass offset,

        S(nu) ~ S(nu_0) + (nu - nu_0) * S_log,

    so the amplitude constrained for S_log means f_NL times the mass
    offset (nu - nu_0). This is the observational fingerprint channel of
    the exceptional point at m^2 = 5 H^2 / 4; see
    github.com/maiconburn/recoverability-criticality
    (DOI 10.5281/zenodo.22156019).

    Computed as a central finite difference of the f_NL-normalized QSF
    shapes, which is stable and convention consistent.
    """

    s_plus = qsf_shape_function(nu_0 + delta, local_model=local_model,
                                k_pivot=k_pivot)
    s_minus = qsf_shape_function(nu_0 - delta, local_model=local_model,
                                 k_pivot=k_pivot)

    def shape(k1, k2, k3):
        return (s_plus(k1, k2, k3) - s_minus(k1, k2, k3)) / (2.0 * delta)

    return shape
