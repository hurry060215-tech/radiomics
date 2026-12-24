"""Real-file tutorial contracts; public licensed voxel data stay outside test assets."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

DIRECTORY = Path(__file__).resolve().parents[1] / "examples/real"


@pytest.fixture(autouse=True)
def example_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(DIRECTORY))


def load(name):
    spec = importlib.util.spec_from_file_location(
        "real_example_" + name, DIRECTORY / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_file_driven_paired_ring_keeps_sample_keys_and_reports_incomplete_pairs(
    tmp_path, native_backend
):
    phantom = DIRECTORY.parents[1] / "golden/ibsi_digital_v1"
    sample = dict(patient_id="P", image=phantom / "image.nii.gz", mask=phantom / "mask.nii.gz")
    cohort = tmp_path / "cohort.csv"
    pd.DataFrame(
        [
            dict(sample, sample_id="001", region="lesion"),
            dict(sample, sample_id="002", organ_mask=sample["mask"]),
            dict(sample, sample_id="003", roi_label="99"),
        ]
    ).to_csv(cohort, index=False)
    output = tmp_path / "paired"
    code = load("paired_roi_ring").main(
        [
            "--cohort",
            str(cohort),
            "--outer-mm",
            "2",
            "--bin-count",
            "8",
            "--preview",
            "--output",
            str(output),
        ]
    )
    assert code == 1
    report = json.loads((output / "summary.json").read_text())
    assert (report["samples"], report["complete_pairs"], report["failed"]) == (3, 1, 2)
    qc = pd.read_csv(output / "pair-qc.csv", dtype={"sample_id": str}).set_index("sample_id")
    assert qc.loc["001", "roi_voxels"] == 74
    assert qc.loc["001", "ring_voxels"] == 6
    assert bool(qc.loc["001", "ring_touches_image_edge"])
    assert "Empty ring" in qc.loc["002", "error"]
    assert "absent" in qc.loc["003", "error"]
    frame = pd.read_csv(output / "paired-features.csv", dtype={"sample_id": str})
    assert frame.sample_id.tolist() == ["001"]
    assert frame.patient_id.tolist() == ["P"]
    assert frame.input_region.tolist() == ["lesion"]
    assert frame.filter(regex="^(roi|ring)::").shape == (1, 54)
    assert frame["roi::original_shape_basic_VoxelCount"].item() == 74
    assert frame["ring::original_shape_basic_VoxelCount"].item() == 6
    assert (output / "region-preview.png").read_bytes().startswith(b"\x89PNG")


def test_external_study_excludes_training_and_holdout_before_writing(
    tmp_path, monkeypatch, native_backend
):
    example = load("train_table")
    rows = pd.DataFrame(
        [
            dict(
                ID=f"S{p}-{j}",
                patient_id=f"P{p}",
                group="train" if p < 24 else "test",
                target="positive" if p % 2 else "negative",
                x=p / 100 + j / 50 + (p % 2) / 10,
            )
            for p in range(30)
            for j in (0, 1)
        ]
    )
    rows.to_csv(tmp_path / "train.csv", index=False)
    for name, target in [("train", "target"), ("external", None)]:
        spec = dict(
            schema_version=1,
            table=name + ".csv",
            id_column="ID",
            patient_column="patient_id",
            cohort_column="group",
            outcome_column=target,
            numeric_features=["x"],
            categorical_features=[],
        )
        (tmp_path / (name + ".json")).write_text(json.dumps(spec), encoding="utf-8")
    output = tmp_path / "out"
    external_path = tmp_path / "external.csv"
    train_args = [
        "train_table.py",
        "train",
        "--study",
        str(tmp_path / "train.json"),
        "--predict-study",
        str(tmp_path / "external.json"),
        "--task",
        "binary",
        "--classes",
        "negative",
        "positive",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", train_args)
    for index, cohort in [(0, "train"), (0, "external_B"), (48, "test"), (48, "external_B")]:
        external = rows.iloc[[index]].drop(columns="target").copy()
        if cohort == "external_B":
            external["ID"] = "new-lesion"
        external["group"] = cohort
        external.to_csv(external_path, index=False)
        with pytest.raises(ValueError, match="cohort"):
            example.main()
        assert not output.exists()

    external = external.assign(ID="new-S", patient_id="new-P", group="external_B")
    external.to_csv(external_path, index=False)
    example.main()
    prediction = pd.read_csv(output / "external-predictions.csv").iloc[0]
    assert (prediction.patient_id, prediction.prediction_type) == ("new-P", "external")

    rows.iloc[[0]].drop(columns="target").to_csv(external_path, index=False)
    replay = tmp_path / "replay"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_table.py",
            "predict",
            "--model",
            str(output / "best-model.rad"),
            "--study",
            str(tmp_path / "external.json"),
            "--output",
            str(replay),
        ],
    )
    example.main()
    assert pd.read_csv(replay / "predictions.csv").iloc[0].prediction_type == "apparent"


def test_patch_entry_never_guesses_ids_layout_or_physical_scale(tmp_path):
    example = load("patch_features")
    manifest = tmp_path / "patches.csv"
    manifest.write_text(
        "path,patient_id,slide_id,tile_id\nimage.png,001,slide,0001\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="supplied x0"):
        example.load_manifest(manifest, "level0")
    rows, parents = example.load_manifest(manifest, "image-local")
    assert rows[0]["patient_id"] == "001" and rows[0]["tile_id"] == "0001"
    assert parents == {"slide": "001"}
    assert example.optional_number(rows[0], "mpp_x_um") is None
    manifest.write_text(
        "path,patient_id,slide_id,tile_id\na.png,P,S,T1\nb.png,P,S,T2\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="one complete source-image"):
        example.load_manifest(manifest, "image-local")


def test_download_bound_reads_at_most_one_byte_past_the_declared_size():
    from io import BytesIO

    example = load("download_public_ct")
    for data, reason in ((b"123", "shorter"), (b"x" * 2048, "exceeds")):
        source = BytesIO(data)
        with pytest.raises(ValueError, match=reason):
            example.bounded_copy(source, BytesIO(), 4)
        assert source.tell() <= 5
    destination = BytesIO()
    example.bounded_copy(BytesIO(b"data"), destination, 4)
    assert destination.getvalue() == b"data"


def test_download_publication_never_replaces_a_racing_writer(tmp_path):
    example = load("download_public_ct")
    first = tmp_path / "finished.file"
    other = tmp_path / "download.part"
    first.write_bytes(b"already written")
    other.write_bytes(b"new")
    with pytest.raises(FileExistsError):
        example.publish_new(other, first)
    assert first.read_bytes() == b"already written"
    example.publish_new(other, tmp_path / "new.file")
    assert (tmp_path / "new.file").read_bytes() == b"new"


def test_download_cache_refuses_git_worktree_and_unapproved_overwrite(tmp_path):
    example = load("download_public_ct")
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / ".git").write_text("worktree marker", encoding="utf-8")
    with pytest.raises(ValueError, match="outside every Git"):
        example.reject_git_output(repository / "cache")
    cache = tmp_path / "external"
    cache.mkdir()
    target = cache / "NOTICE.md"
    example.exclusive_text(target, "fixed notice\n")
    example.exclusive_text(target, "fixed notice\n")
    with pytest.raises(FileExistsError):
        example.exclusive_text(target, "different\n")


def test_license_ack_precedes_directory_creation_network_and_fixed_size_and_sha_are_checked(
    tmp_path, monkeypatch
):
    example = load("download_public_ct")
    destination = tmp_path / "must-not-exist"
    monkeypatch.setattr(sys, "argv", ["download_public_ct.py", "--output", str(destination)])

    def network_must_not_run(*args, **kwargs):
        raise AssertionError("Network attempted before license ACK.")

    monkeypatch.setattr(example.urllib.request, "urlopen", network_must_not_run)
    with pytest.raises(SystemExit) as error:
        example.main()
    assert error.value.code == 2 and not destination.exists()
    path = tmp_path / "file"
    path.write_bytes(b"abc")
    digest = example.sha256(path)
    example.verify_source_file(path, dict(bytes=3, sha256=digest))
    with pytest.raises(ValueError, match="byte size"):
        example.verify_source_file(path, dict(bytes=4, sha256=digest))
    with pytest.raises(ValueError, match="SHA256"):
        example.verify_source_file(path, dict(bytes=3, sha256="0" * 64))


def test_level0_sampling_preserves_rgb_and_coordinates(tmp_path):
    import numpy as np
    from PIL import Image, TiffImagePlugin

    example = load("svs_patch_manifest")
    pixels = np.arange(16 * 12 * 3, dtype=np.uint8).reshape((12, 16, 3))
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[270] = "Aperio synthetic test fixture"
    slide = tmp_path / "input.svs"
    Image.fromarray(pixels).save(slide, format="TIFF", tiffinfo=info)
    out = tmp_path / "patches"
    example.sample_slide(slide, "test-slide", out, tile_size=4, grid=2)
    records = pd.read_csv(out / "patches.csv")
    assert list(zip(records.x0, records.y0)) == [(2, 1), (10, 1), (2, 7), (10, 7)]
    for row in records.itertuples():
        with Image.open(out / row.path) as patch:
            assert np.array_equal(
                np.asarray(patch), pixels[row.y0 : row.y0 + 4, row.x0 : row.x0 + 4]
            )
    canvas = json.loads((out / "canvas.json").read_text())["test-slide"]
    assert canvas == dict(width=16, height=12, origin0=[0, 0], pixel_size0=[1, 1])
    with pytest.raises(ValueError, match="does not fit"):
        example.sample_slide(slide, "test-slide", tmp_path / "invalid", 10, 2)


def test_holdout_plot_requires_identical_record_sets(tmp_path):
    example = load("plot_local_validation")
    labels = tmp_path / "labels.csv"
    labels.write_text("ID,label,group\na,0,val\nb,1,val\nc,1,train\n")
    scores = tmp_path / "predictions.csv"
    scores.write_text("ID,view,probability,group\nb,image,0.9,val\na,image,0.2,val\n")
    assert example.load_predictions(scores, labels).label.tolist() == [1, 0]
    scores.write_text("ID,view,probability,group\nb,image,0.9,val\nc,image,0.2,val\n")
    with pytest.raises(ValueError, match="identities differ"):
        example.load_predictions(scores, labels)
