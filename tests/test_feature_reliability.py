"""Feature-level agreement must follow subject and feature keys, not row order."""

import json

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")


@pytest.mark.parametrize("kind", ["ICC(2,1)", "ICC(3,1)"])
def test_per_feature_aligned_icc_matches_native_matrix_and_reports_unavailable_values(kind):
    rng = np.random.default_rng(92)
    original = rng.normal(size=(20, 3))
    readers = [
        pd.DataFrame(
            original + rng.normal(size=original.shape) * scale,
            columns=list("abc"),
            index=[f"00{i}" for i in range(len(original))],
        )
        for scale in (0.02, 0.1, 0.24)
    ]
    readers[0].loc["001", "b"] = np.nan
    result = rad.reliability.feature_icc(
        [readers[0], readers[1].iloc[::-1, ::-1], readers[2]],
        kind=kind,
        confidence=0.9,
        threshold=0.5,
        criterion="ci_low",
    ).set_index("feature")
    expected = rad.icc(np.column_stack([r.a for r in readers]), kind=kind, confidence=0.9)
    assert result.loc["a", "estimate"] == expected["estimate"]
    assert result.loc["a", "ci_low"] == expected["confidence_interval"][0]
    assert result.loc["a", "selected"] and not result.loc["b", "selected"]
    assert "nonfinite" in result.loc["b", "diagnostics"]
    with pytest.raises(ValueError, match="identical"):
        rad.reliability.feature_icc([readers[0], readers[1].iloc[1:]], kind=kind)
    repeat = rad.reliability.feature_icc([readers[0], readers[0]], kind=kind)
    assert repeat.repeat_control.all() and not repeat.selected.any()


def test_cli_filters_stable_features_and_preserves_padded_keys(tmp_path):
    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    first.write_text("ID,x,y\n001,1,0\n002,2,2\n003,3,5\n004,4,9\n")
    second.write_text("ID,y,x\n003,4,3\n004,0,4\n002,8,2.1\n001,7,1\n")
    output = tmp_path / "result"
    rad.reliability.main(
        [
            "--readers",
            str(first),
            str(second),
            "--id",
            "ID",
            "--features",
            "x",
            "y",
            "--kind",
            "ICC(2,1)",
            "--output",
            str(output),
        ]
    )
    assert json.loads((output / "summary.json").read_text())["selected"] == ["x"]
    assert pd.read_csv(output / "stable-features.csv", dtype=str).ID.tolist() == [
        "001",
        "002",
        "003",
        "004",
    ]
