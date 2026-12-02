import importlib
import json
import runpy
import sys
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


def test_file_workflow_compares_nonidentical_paired_delineations(
    tmp_path, monkeypatch, native_backend
):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "examples" / "real"))
    example = importlib.import_module("repeated_roi_icc")
    write_nifti = runpy.run_path(str(root / "tests" / "test_native_extraction.py"))["write_nifti"]
    readers = [tmp_path / name for name in ("reader-a", "reader-b")]
    for reader in readers:
        for subdir in ("images", "masks"):
            (reader / subdir).mkdir(parents=True)
    grid = np.indices((4, 8, 9))
    values = 25 + grid[1] + grid[2] ** 2
    dice = []
    for index in range(6):
        name = f"synthetic-{index:02d}.nii"
        radius = 2.0 + 0.2 * index
        mask_a = ((grid - np.array([1, 4, 4])[:, None, None, None]) ** 2).sum(axis=0) <= radius**2
        mask_b = ((grid - np.array([1, 5, 4 + index % 2])[:, None, None, None]) ** 2).sum(
            axis=0
        ) <= (radius + 0.15 * (-1) ** index) ** 2
        for reader, mask in zip(readers, (mask_a, mask_b)):
            shape_xyz = tuple(reversed(values.shape))
            write_nifti(reader / "images" / name, (values + index).ravel(), shape_xyz)
            write_nifti(reader / "masks" / name, mask.ravel(), shape_xyz)
        dice.append(2.0 * np.count_nonzero(mask_a & mask_b) / (mask_a.sum() + mask_b.sum()))
    output = tmp_path / "icc"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "repeated_roi_icc.py",
            "--first",
            str(readers[0]),
            "--second",
            str(readers[1]),
            "--output",
            str(output),
        ],
    )
    example.main()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_pairs"] == summary["identical_image_files"] == 6
    assert summary["different_effective_rois"] == 6
    assert summary["identical_mask_files"] == 0
    assert summary["finite_intervals"] > 0
    qc = pd.read_csv(output / "pair-qc.csv")
    np.testing.assert_allclose(qc["roi_dice"], dice, rtol=0, atol=1e-13)
