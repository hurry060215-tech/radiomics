"""Offline, synthetic tests. No real MRI file or patient identifier is stored here."""

import csv
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics import _public_mri as mri


def identity(contents):
    return len(contents), hashlib.sha256(contents).hexdigest()


def write_mat(h5, **fields):
    raw = io.BytesIO()
    with h5.File(raw, "w") as file:
        node = file if "cvind" in fields else file.create_group("cjdata")
        for key, val in fields.items():
            node.create_dataset(key, data=val)
    return raw.getvalue()


def cohort_files(directory, patients=60):
    h5 = pytest.importorskip("h5py")
    text = b"Generated solely for an offline software test."
    (directory / "README.txt").write_bytes(text)
    cv = write_mat(h5, cvind=[np.repeat(np.arange(patients) % 5 + 1, 2)])
    (directory / "cvind.mat").write_bytes(cv)
    spec = {"README 2024.txt": identity(text), "cvind.mat": identity(cv)}
    rng = np.random.default_rng(12)
    for block in range(4):
        width = 2 * patients // 4
        start = block * width + 1
        stop = (block + 1) * width
        name = f"brainTumorDataPublic_{start}-{stop}.zip"
        with zipfile.ZipFile(directory / name, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for index in reversed(range(start, stop + 1)):
                person = (index - 1) // 2
                label = 1 + person % 3
                code = "artificial-key-" + str(person)
                values = rng.integers(0, 256, size=(19, 23), dtype=np.int16)
                values[4:16, 4:18] += label * 4
                labels = np.zeros(values.shape, dtype=np.uint8)
                labels[4 : 12 + index % 2, 4:15] = 1
                member = write_mat(
                    h5,
                    PID=np.array([ord(c) for c in code])[:, None],
                    label=[[float(label)]],
                    image=values.T,
                    tumorMask=labels.T,
                )
                archive.writestr(f"{index}.mat", member)
        spec[name] = identity((directory / name).read_bytes())
    return spec


def test_input_check_is_exact_and_never_downloads_or_repairs(tmp_path):
    file = tmp_path / "cvind.mat"
    spec = {file.name: identity(b"file")}
    with pytest.raises(FileNotFoundError, match="Figshare"):
        mri._checked(tmp_path, file.name, spec)
    file.write_bytes(b"wrong size")
    with pytest.raises(ValueError, match="byte count"):
        mri._checked(tmp_path, file.name, spec)
    file.write_bytes(b"data")
    with pytest.raises(ValueError, match="SHA-256"):
        mri._checked(tmp_path, file.name, spec)
    assert file.read_bytes() == b"data"
    assert len(mri.FILES) == 6


def test_chooser_uses_area_fraction_then_lowest_ordinal_and_checks_identity():
    def item(ordinal, n, size=12, fold=1, label=1):
        roi = np.zeros((size, size), dtype=np.uint8)
        roi.ravel()[:n] = 1
        return "generated", ordinal, label, fold, np.full_like(roi, ordinal), roi

    sample = [item(4, 20), item(3, 5, 6), item(1, 32, 24)]
    best, counts, shapes, classes = mri._choose(sample)
    assert -best["generated"][0][1] == 3
    assert counts["generated"] == classes["meningioma"] == 3
    assert len(shapes) == 3
    for invalid in (item(5, 10, label=2), item(5, 10, fold=2)):
        with pytest.raises(ValueError, match="crosses folds"):
            mri._choose([sample[0], invalid])
    with pytest.raises(ValueError, match="Duplicate image"):
        mri._choose([sample[0], sample[0]])


def test_archive_layout_truncation_and_invalid_roi(tmp_path):
    h5 = pytest.importorskip("h5py")
    spec = cohort_files(tmp_path, 20)
    with pytest.raises(ValueError, match="byte count"):
        rad.datasets.public_brain_mri(tmp_path)
    invalid = write_mat(h5, PID=[[65]], label=[[1]], image=[[0, 1]], tumorMask=[[0, 0]])
    with pytest.raises(ValueError, match="nonempty"):
        mri._member(h5, io.BytesIO(invalid), 1, 1)
    name = "brainTumorDataPublic_1-10.zip"
    with zipfile.ZipFile(tmp_path / name, "w") as z:
        z.writestr("../11.mat", b"untrusted")
    spec[name] = identity((tmp_path / name).read_bytes())
    with pytest.raises(ValueError, match="archive member"):
        list(mri._series(tmp_path, spec))
    assert not (tmp_path.parent / "11.mat").exists()


def test_held_out_scores_do_not_depend_on_outcomes(tmp_path, native_backend):
    rng = np.random.default_rng(84)
    x = pd.DataFrame(rng.normal(size=(75, 10)), columns=[f"f{i}" for i in range(10)])
    names = list(x)
    x["fold"] = np.arange(len(x)) % 5 + 1
    x["outcome"] = [mri.CLASSES[i % 3] for i in range(len(x))]
    x["patient_id"] = [f"case-{i}" for i in range(len(x))]
    a, features, error = mri._run_fold(x, names, 2, tmp_path / "a")
    x.loc[x.fold == 2, "outcome"] = np.roll(x.loc[x.fold == 2, "outcome"].to_numpy(), 1)
    b, changed, other = mri._run_fold(x, names, 2, tmp_path / "b")
    assert features == changed and error == other
    assert not a.outcome.equals(b.outcome)
    pd.testing.assert_frame_equal(
        a.filter(like="probability::"), b.filter(like="probability::"), check_exact=True
    )


def test_all_folds_reload_without_labels_and_cover_each_patient_once(tmp_path, native_backend):
    spec = cohort_files(tmp_path)
    frame, features, summary = mri._measure(mri._series(tmp_path, spec))
    assert len(frame) == 60 and len(features) == 55
    assert not any("shape" in name for name in features)
    assert summary["input_slices"] == 120 and summary["unselected_slices"] == 60
    assert frame.source_slice.tolist() == list(range(1, 121, 2))
    assert set(frame.matrix) == {"19x23"}
    cohort = mri.BrainMRICohort(frame, features, summary)
    copied = cohort.data
    copied.loc[:, "fold"] = 1
    assert len(cohort.flow) == 5 and cohort.flow.patients.eq(12).all()
    assert not frame.patient_id.str.contains("artificial-key").any()
    out = tmp_path / "study"
    study = cohort.validate(out)
    assert study.path == out and study.summary["verified_rows"] == 60
    assert study.summary["maximum_error"] <= 1e-10
    assert study.metrics.fold.tolist() == ["1", "2", "3", "4", "5", "pooled"]
    assert study.metrics.iloc[-1].n == 60
    predictions = pd.read_csv(out / "predictions.csv")
    assert predictions.patient_id.is_unique and len(predictions) == 60
    assert set(predictions.patient_id) == set(frame.patient_id)
    assert (out / "report/figures/figure-01.png").read_bytes().startswith(b"\x89PNG")
    assert (out / "report/report.pdf").read_bytes().startswith(b"%PDF")
    assert json.loads((out / "summary.json").read_bytes())["physical_units"] == "unknown"
    assert "artificial-key" not in (out / "patients.csv").read_text(encoding="utf8")
    for i in range(1, 6):
        directory = out / f"fold-{i}"
        expected = predictions.loc[predictions.fold == i].set_index("patient_id").sort_index()
        train = set(pd.read_csv(directory / "tables/folds.csv").patient_id)
        assert set(expected.index).isdisjoint(train) and len(train) == 48
        with (directory / "unlabeled.csv").open(encoding="utf8", newline="") as handle:
            assert set(next(csv.reader(handle))) == {"patient_id", *features}
        frozen = rad.ml.load(directory)
        replay = frozen.predict(
            pd.read_csv(directory / "unlabeled.csv", float_precision="round_trip")
        )
        replay = replay.set_index("patient_id").sort_index()
        pd.testing.assert_frame_equal(
            expected.filter(like="probability::"),
            replay.filter(like="probability::"),
            atol=1e-12,
            rtol=1e-12,
        )
    actual = pd.crosstab(predictions.outcome, predictions.prediction).reindex(
        index=mri.CLASSES, columns=mri.CLASSES, fill_value=0
    )
    np.testing.assert_array_equal(actual, study.tables["confusion"].iloc[:, 1:])
    with pytest.raises(FileExistsError):
        cohort.validate(out)
