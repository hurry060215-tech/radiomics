import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_paired_icc_keeps_degenerate_limits_and_rejects_misaligned_cases(
    monkeypatch, native_backend
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "real"))
    example = importlib.import_module("repeated_roi_icc")
    values = np.arange(1.0, 11.0)
    one = pd.DataFrame({"varying": values, "constant": np.ones_like(values)})
    duplicated = example.feature_iccs(one, one).set_index("feature")
    assert duplicated.loc["varying", "estimate"] == 1.0
    assert np.isnan(duplicated.loc["varying", "ci_low"])
    assert "zero_residual_variance" in duplicated.loc["varying", "diagnostics"]
    assert np.isnan(duplicated.loc["constant", "estimate"])
    changed = one.copy()
    changed.loc[::2, "varying"] += 1
    result = example.feature_iccs(one, changed).set_index("feature").loc["varying"]
    assert result.ci_low < result.estimate < result.ci_high
    with pytest.raises(ValueError, match="case and feature identities"):
        example.feature_iccs(one, one.iloc[::-1])
