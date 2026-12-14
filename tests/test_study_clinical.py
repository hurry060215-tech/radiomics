"""An independent LP and GLM check for roundoff in complete-case clinical inference."""

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")


@pytest.mark.parametrize("seed", [0, 7])
def test_overlap_dual_matches_independent_lp_and_glm(seed):
    scipy = pytest.importorskip("scipy.optimize")
    sm = pytest.importorskip("statsmodels.api")
    values = np.random.default_rng(seed).integers(-20, 20, size=(6, 2))
    target = np.arange(6) % 2
    data = pd.DataFrame(values, columns=["a", "b"]).assign(ID=np.arange(6), response=target)
    expected = sm.GLM(target, sm.add_constant(values), family=sm.families.Binomial()).fit(tol=1e-13)
    actual = rad.multivariable_logistic(data, "response", ["a", "b"], backend="rust")
    diagnostic = actual.model["separation"]
    assert diagnostic["status"] == "no_separation_detected"
    design = sm.add_constant(values) / diagnostic["column_scales"]
    signed = design * (2 * target[:, None] - 1)
    lp = scipy.linprog(
        -signed.sum(axis=0),
        A_ub=-signed,
        b_ub=np.zeros(len(target)),
        bounds=(-1, 1),
        method="highs",
    )
    assert lp.success
    assert lp.fun == pytest.approx(0.0, abs=1e-12)
    if diagnostic["solver_objective"] != 0.0:
        certificate = diagnostic["overlap_certificate"]
        weights = np.array(certificate["weights"])
        assert (weights > 0).all()
        assert np.linalg.norm(signed.T @ weights) <= certificate["residual_norm_upper"]
        minimum = np.linalg.svd(signed, compute_uv=False)[-1]
        assert certificate["residual_norm_upper"] < weights.min() * minimum / 2
        assert diagnostic["raw_recomputed_objective"] == pytest.approx(
            sum(diagnostic["raw_solver_margins"]), abs=1e-24
        )
    np.testing.assert_allclose(actual.table.coefficient, expected.params, atol=1e-9)
    np.testing.assert_allclose(actual.table.standard_error, expected.bse, atol=1e-8)
    np.testing.assert_allclose(actual.table.p_value, expected.pvalues, atol=1e-8)
