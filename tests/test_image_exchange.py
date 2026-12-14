"""Whole-batch parity, content invalidation, detached payloads and visit pairing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")


def _pairs(n=3):
    base = Path(__file__).parents[1] / "golden/ibsi_digital_v1"
    return pd.DataFrame(
        [
            dict(
                ID=f"00{i}",
                patient_id=f"P{i}",
                image=base / "image.nii.gz",
                mask=base / "mask.nii.gz",
            )
            for i in reversed(range(n))
        ]
    )


def test_sequence_audit_checks_duplicate_values_and_unknown_patient_coverage(tmp_path):
    df = _pairs()
    other = df.iloc[:2].copy()
    audit = rad.multimodal.audit({"CT": df, "DWI": other})
    assert len(audit) == 5 and audit.status.eq("measured").all()
    assert audit.shared_across_patients.all()
    repeats = audit.query("sequence == 'DWI'")
    assert repeats.identical_image_to.eq("CT").all() and repeats.identical_grid.all()
    assert audit.loc[audit.patient_id == "P0", "missing_sequences"].item() == "DWI"
    headers = rad.multimodal.audit({"CT": df}, headers_only=True)
    assert headers.status.eq("header_only").all()
    assert "image_sha256" not in headers
    broken = df.copy()
    broken.loc[0, "image"] = tmp_path / "missing.nii.gz"
    checked = rad.multimodal.audit({"CT": broken})
    assert checked.status.eq("read_error").sum() == 1
    assert checked.status.eq("measured").sum() == 2
    assert pd.isna(checked.loc[checked.status == "read_error", "shared_across_patients"].item())


def test_sequence_match_reports_shared_masks_separately_from_repeated_images():
    sample = rad.datasets.phantom()
    other = rad.image.from_array(
        sample.image.array + 1, affine=sample.image.affine, spatial_unit="mm"
    )
    changed = rad.ImageSample(sample.metadata, other, sample.mask)
    check = rad.multimodal.align(
        {"A": sample, "B": changed, "C": sample}, reference="A", method="identity"
    )
    assert check.qc.identical_image_to.tolist() == ["", "", "A"]
    assert check.qc.identical_roi_to.tolist() == ["", "A", "A"]
    with pytest.raises(ValueError, match="Repeated patient"):
        repeated = rad.ImageSample(
            {**sample.metadata, "sample_id": "other"}, sample.image, sample.mask
        )
        rad.multimodal.audit({"A": [sample, repeated]})


def test_reordered_stream_reload_and_content_cache_are_identical(tmp_path, monkeypatch):
    frame = _pairs()
    options = dict(profile="original", bin_count=16, cache=tmp_path / "cache")
    summary = rad.features.stream(frame, tmp_path / "one", chunk_size=1, **options)
    assert summary["cache_hits"] == 0
    table = rad.read_feature_table(tmp_path / "one/features.csv")
    expected = rad.filters.extract(frame, profile="original", bin_count=16)
    pd.testing.assert_frame_equal(table.features, expected.features)
    assert table.input_protocol == expected.feature_table.input_protocol
    assert table.metadata.patient_id.tolist() == ["P0", "P1", "P2"]
    original = rad.filters._extract_sample
    calls = []

    def count(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(rad.filters, "_extract_sample", count)
    resumed = rad.features.stream(
        frame.iloc[::-1], tmp_path / "two", chunk_size=2, n_jobs=2, **options
    )
    assert resumed["cache_hits"] == 3 and not calls
    next((tmp_path / "cache").glob("*.json")).write_text("interrupted")
    rad.filters.extract(frame, **options)
    assert len(calls) == 1
    rad.filters.extract(frame, **dict(options, bin_count=8))
    assert len(calls) == 4
    with pytest.raises(FileExistsError):
        rad.features.stream(frame, tmp_path / "two", **options)
    with pytest.raises(ValueError, match="unique"):
        rad.features.stream(pd.concat([frame, frame]), tmp_path / "bad", **options)


def test_detached_raw_invalidation_and_missing_case_flow(tmp_path):
    pytest.importorskip("SimpleITK")
    frame = _pairs(2)
    sample = rad.datasets.phantom()
    for key, vol in (("image", sample.image), ("mask", sample.mask)):
        path = rad.io.write_volume(vol, tmp_path / (key + ".mhd"))
        frame.loc[:, key] = str(path)
    frame.loc[0, "image"] = str(tmp_path / "missing.nii")
    options = dict(on_error="record", cache=tmp_path / "cache", profile="original", bin_width=4)
    result = rad.features.stream(frame, tmp_path / "output", chunk_size=1, **options)
    assert result["n_excluded"] == 1 and result["status"] == "partial"
    assert len(rad.read_feature_table(tmp_path / "output/features.csv").features) == 1
    raw = tmp_path / "image.zraw"
    if not raw.exists():
        raw = tmp_path / "image.raw"
    updated = bytearray(raw.read_bytes())
    updated[0] ^= 1
    raw.write_bytes(updated)
    assert rad.features.stream(frame, tmp_path / "changed", **options)["cache_hits"] == 0


def test_multiple_visits_reuse_native_delta_and_detect_incomplete_samples():
    data = pd.DataFrame(
        [
            dict(
                sample_id=f"{p}-{t}",
                patient_id=f"P{p}",
                lesion_id="L",
                region="tumor",
                modality="CT",
                timepoint=t,
                mean=p + i,
            )
            for p in range(2)
            for i, t in enumerate(("pre", "post", "late"))
        ]
    )
    params = dict(
        visits=["pre", "post", "late"],
        features=["mean"],
        comparison="all",
        zero_denominator="missing",
    )
    result = rad.delta.analyze(data.sample(frac=1, random_state=0), **params)
    wide = result.wide()
    assert len(result.pairs) == 6 and len(wide) == 2
    assert wide["pre->late::mean::difference"].tolist() == [2, 2]
    assert np.isnan(wide["pre->late::mean::ratio"].iloc[0])
    with pytest.raises(ValueError, match="Unpaired"):
        rad.delta.analyze(data.iloc[:-1], **params)


def test_early_and_late_fusion_are_paired_on_shared_partitions():
    data = rad.datasets.binary().dropna(subset=["outcome"])
    result = rad.multimodal.compare(
        data, {"CT": ["texture"], "MR": ["volume"], "Clinical": ["age"]}
    )
    assert len(result.models) == 7
    assert len(result.metrics.query("group=='test'")) == 8
    assert all(
        fit.split_plan.fingerprint == result.split_plan.fingerprint
        for fit in result.models.values()
    )
    a = pd.DataFrame(dict(ID=["A", "B"], patient_id=["1", "2"], mean=[1, 2]))
    b = a.iloc[::-1].copy()
    joined = rad.multimodal.combine({"CT": a, "MR": b})
    np.testing.assert_array_equal(joined["CT::mean"], joined["MR::mean"])
    with pytest.raises(ValueError, match="identities"):
        rad.multimodal.combine({"CT": a, "MR": b.assign(patient_id=["1", "2"])})
