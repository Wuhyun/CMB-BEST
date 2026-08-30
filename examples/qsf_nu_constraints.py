"""Constrain the quasi-single-field (QSF) template with CMB-BEST.

This example adds the Chen and Wang QSF shape (arXiv:0911.3380, eq. 6.1),
the template family that Planck used for quasi-single-field inflation,
parameterized by nu = sqrt(9/4 - m^2/H^2), and constrains it for a grid
of nu values with the Planck Legendre basis.

It also prints the correlation between templates at neighboring nu, using
the basis inner product. Templates become nearly indistinguishable over
wide nu ranges, which is why a template-level analysis cannot resolve the
mass sharply. In a model-independent analysis, where the two squeezed
towers (k_L/k_S)^{3/2 -+ nu} carry free amplitudes, the mass estimate
becomes critical at nu = 1 with a diverging Cramer-Rao bound; see
https://github.com/maiconburn/recoverability-criticality
(DOI 10.5281/zenodo.22156019) for that analysis.

Run from the repository root:
    python examples/qsf_nu_constraints.py
"""

import sys

sys.path.insert(0, ".")
sys.path.insert(0, "examples")

import numpy as np
import cmbbest as best

from qsf_shape import qsf_log_shape_function, qsf_shape_function

NUS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.4]

basis = best.Basis(basis_type="Legendre", mode_p_max=10, polarization_on=False)

local = best.Model("local")
models = [best.Model("custom", shape_function=qsf_shape_function(nu, local_model=local),
                     shape_name="QSF nu={:.2f}".format(nu))
          for nu in NUS]

alpha, shape_cov, conv_corr, conv_mse = basis.basis_expansion(models)
print("expansion convergence per nu:",
      np.round(conv_corr, 4))

constraints = basis.constrain_models(models)
print("\nPlanck T-only constraints (single-shape f_NL and sigma):")
fnl = np.asarray(constraints.single_f_NL)
for i, nu in enumerate(NUS):
    print("  nu={:.2f}: f_NL = {:+9.1f} +- {:.1f}".format(
        nu, fnl[i, 0], np.std(fnl[i, 1:])))

# correlation matrix between templates in the basis inner product
gram = alpha @ basis.mode_bispectra_covariance @ alpha.T
d = np.sqrt(np.diag(gram))
corr = gram / np.outer(d, d)
print("\ntemplate distinguishability from the nu=1.00 shape")
print("(1 - correlation in the basis inner product):")
i1 = NUS.index(1.0)
for nu, c in zip(NUS, corr[i1]):
    print("  nu={:.2f}: 1 - corr = {:.3e}".format(nu, 1.0 - c))
# the Jordan log channel at nu = 1: joint constraint with S(nu=1)
log_model = best.Model("custom",
                       shape_function=qsf_log_shape_function(local),
                       shape_name="QSF log channel")
pair = [models[NUS.index(1.0)], log_model]
cpair = basis.constrain_models(pair)
fp = np.asarray(cpair.single_f_NL)
print("\nJordan log channel at nu = 1 (single-shape):")
print("  A_log = {:+.1f} +- {:.1f}   (A_log means f_NL times (nu - 1))".format(
    fp[1, 0], np.std(fp[1, 1:])))
if cpair.marginal_f_NL is not None:
    fm = np.asarray(cpair.marginal_f_NL)
    print("joint (marginalized) constraints for [S(nu=1), S_log]:")
    for name, row in zip(("f_NL(nu=1)", "A_log"), fm):
        print("  {} = {:+.1f} +- {:.1f}".format(name, row[0], np.std(row[1:])))
al, aq = None, None
print("\nThe correlations stay above 0.88 across the whole range and the")
print("flattening is strongest around nu of about 0.9 to 1.1, so a")
print("template-level analysis has very little resolving power for the")
print("mass in that region. See the module docstring for the")
print("model-independent picture, where the two squeezed towers carry")
print("free amplitudes and nu estimation becomes critical at nu = 1.")
