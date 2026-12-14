"""Independent neuroCombat 0.2.12 comparisons and out-of-sample invariants."""

import json

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics.harmonization import ComBat

pytestmark = pytest.mark.usefixtures("native_backend")

# neuroCombat(dat=x[names].values.T, covars=x[['age','sex','center']],
#   batch_col='center', categorical_cols=['sex'], continuous_cols=['age'],
#   parametric=method=='parametric', eb=method!='location_scale', ref_batch=ref)
# Sum one predetermined output row per site, without disclosing actual clinical inputs.
EXPECTED = [
    (
        "parametric",
        None,
        [
            -2.89853063629916,
            0.595948018754331,
            -2.34072584540665,
            -0.671015404752729,
            -0.559968544054377,
        ],
    ),
    (
        "parametric",
        "Y",
        [1.991172792596, 0.936505168407, -1.700889835646, -1.411828322614, 0.509905689544],
    ),
    (
        "nonparametric",
        None,
        [
            -2.55608168128620,
            0.74744179127192,
            -2.53338883916948,
            -0.53846257244219,
            -0.68601005762485,
        ],
    ),
    (
        "nonparametric",
        "Y",
        [
            0.87865821917205,
            0.21272116946811,
            -1.31721818506789,
            -1.4209146310944,
            -0.34077128633286,
        ],
    ),
    (
        "location_scale",
        None,
        [
            -2.71307661129275,
            0.40502406587872,
            -2.39212081153881,
            -0.93238691508205,
            -0.67796875991847,
        ],
    ),
    (
        "location_scale",
        "Y",
        [
            1.61008178570329,
            0.91093234616156,
            -1.95623267787394,
            -1.66391956266879,
            0.44822095124262,
        ],
    ),
]


@pytest.mark.parametrize("method,reference,expected", EXPECTED)
def test_frozen_combat_reference(method, reference, expected):
    names = list("abcde")
    data = pd.DataFrame(np.random.default_rng(635).normal(size=(30, 5)), columns=names)
    data["center"] = np.repeat(["X", "Y", "Z"], 10)
    data["age"] = np.tile(np.arange(10), 3) ** 2 + 20
    data["sex"] = np.tile(["F", "M"], 15)
    data.loc[10:19, "a"] += 2
    data.loc[20:, "b"] *= 2.5
    fit = ComBat(
        features=names,
        covariates=["age", "sex"],
        categorical=["sex"],
        method=method,
        reference=reference,
    )
    output = fit.fit_transform(data)
    tol = 1e-5 if method == "parametric" else 1e-11
    np.testing.assert_allclose(output.loc[[2, 14, 27], names].sum(), expected, atol=tol, rtol=0)
    if reference:
        np.testing.assert_array_equal(output.loc[10:19, names], data.loc[10:19, names])
    pd.testing.assert_frame_equal(output, fit.transform(data.sample(frac=1)).sort_index())


def test_frozen_site_adaptation_preserves_validation_independence(tmp_path):
    data = rad.datasets.multicenter()
    train = data.query("split=='train' and center!='C'")
    val = data.query("split=='val' and center!='C'")
    test = data.query("split=='val' and center=='C'")
    calib = data.query("split=='train' and center=='C'")
    fit = ComBat(covariates=["age", "sex"], categorical=["sex"], smooth=["age"]).fit(train)
    original = fit.fingerprint
    with pytest.raises(ValueError, match="Unknown center"):
        fit.transform(test)
    adapted = fit.adapt(calib)
    assert adapted.fingerprint == original and len(adapted.diagnostics) == 3
    assert len(fit.diagnostics) == 2 and adapted.diagnostics.calibration.sum() == 1
    with pytest.raises(ValueError, match="new centers"):
        adapted.adapt(calib)
    expected = adapted.transform(test)
    pd.testing.assert_frame_equal(expected.iloc[:1], adapted.transform(test.iloc[:1]))
    pd.testing.assert_frame_equal(adapted.transform(val), fit.transform(val))
    assert "outcome" not in fit.columns_
    assert "patient_id" not in fit.columns_
    with pytest.raises(ValueError, match="already"):
        adapted.transform(expected)
    path = tmp_path / "fit.json"
    adapted.save(path)
    assert "SIM-" not in path.read_text()
    pd.testing.assert_frame_equal(ComBat.load(path).transform(test), expected)
    payload = json.loads(path.read_text())
    payload["state"]["intercept"][0] += 0.1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum"):
        ComBat.load(path)


def test_strict_design_and_diagnostic_behavior():
    data = rad.datasets.multicenter()
    data["constant"] = 2
    model = ComBat(covariates=["age", "sex"], categorical=["sex"])
    result = model.fit_transform(data)
    assert (result.constant == 2).all()
    assert result[["patient_id", "outcome", "split"]].equals(
        data[["patient_id", "outcome", "split"]]
    )
    comparison = model.diagnose(data).groupby("stage").eta_squared.mean()
    assert comparison.after < comparison.before
    assert len(model.plot(data).axes) == 2
    with pytest.raises(ValueError, match="Confounded"):
        model.fit(data.assign(sex=data.center))
    with pytest.raises(ValueError, match="two observations"):
        model.fit(pd.concat([data.query("center=='A'"), data.tail(1)]))
    with pytest.raises(ValueError, match="Unknown level"):
        model.transform(data.assign(sex="new"))
    with pytest.raises(ValueError, match="finite"):
        model.transform(data.assign(rad_000=np.inf))
