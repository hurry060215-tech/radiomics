"""Typed WSI ownership, metadata-only transport, and legacy boundary equivalence."""

import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")
GOLDEN = Path(__file__).resolve().parents[1] / "golden/python_golden_v1"
METHODS = (
    "validate_tile_table_typed",
    "align_tile_embeddings_typed",
    "pathology_aggregate_typed",
    "pathology_raster_typed",
    "pathology_tiles_typed",
    "pathology_patch_typed",
    "pathology_masks_typed",
    "pathology_overlay_typed",
)


@pytest.fixture
def tile_inputs():
    data = json.loads((GOLDEN / "pathology_aggregate_inputs.json").read_text())
    records = [row for row in data["tiles"] if row["slide_id"] == "A"]
    table = dict(
        tiles=records,
        features=None,
        feature_names=[],
        slide_patients={"A": "P1"},
        slide_status={"A": "provided"},
    )
    return table, data["overlay"]


@pytest.fixture
def trace(monkeypatch, native_backend):
    """Require native entry points and reject accidental use of a list transport."""
    calls = []

    def legacy(*args):
        pytest.fail("unexpected legacy JSON or explicit table export")

    for name in (
        "align_tile_embeddings",
        "validate_tile_table",
        "pathology_json",
        "pathology_tiles",
        "pathology_overlay",
    ):
        monkeypatch.setattr(native_backend, name, legacy)

    def traced(name, method):
        def call(*args, **kwargs):
            calls.append(name)
            for arg in (*args, *kwargs.values()):
                if isinstance(arg, str) and arg.startswith("{"):
                    metadata = json.loads(arg)
                    assert metadata.get("features") is None
                    assert (
                        not {"table", "pixels", "labels", "scores", "tissue_mask"} & metadata.keys()
                    )
                    for row in metadata.get("predictions", {}).get("rows", []):
                        assert row["probabilities"] == [] and row["value"] is None
                elif isinstance(arg, np.ndarray):
                    assert arg.flags.c_contiguous and arg.flags.aligned
            return method(*args, **kwargs)

        return call

    for name in METHODS:
        monkeypatch.setattr(native_backend, name, traced(name, getattr(native_backend, name)))
    return calls


def test_embedding_ownership_missing_roundtrip_and_lazy_hierarchy(tile_inputs, trace, monkeypatch):
    table, _ = tile_inputs
    raw = np.arange(3 * 512, dtype=np.float32).reshape(3, -1)[:, ::-1]
    raw[1, 0] = np.nan
    expected = raw[[2, 1, 0]].astype(float)
    result = rad.interop.from_arrays(raw, tile_ids=["A3", "A2", "A1"], tiles=table)
    raw.fill(-9)
    np.testing.assert_equal(result.features, expected)
    assert len(result) == 3
    assert result["features"]["missing"][512]
    assert result["features"]["values"][512] == 0
    assert len(result.feature_names) == 512
    snapshot = result.to_dict()
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == snapshot
    for item in (
        rad.TileTable(result),
        rad.TileTable(snapshot),
        pickle.loads(pickle.dumps(result)),
    ):
        assert item.to_dict() == snapshot
        item.features.fill(-1)
        np.testing.assert_equal(item.features, expected)
    with pytest.raises(ValueError, match="already has features"):
        rad.interop.from_arrays(expected, tile_ids=["A1", "A2", "A3"], tiles=result)
    monkeypatch.setattr(rad.TileTable, "to_dict", lambda *args: pytest.fail("Unexpected export"))
    summary = rad.pathology.aggregate(result, patient_stats=["mean"])
    assert isinstance(summary.patient_features, rad.FeatureTable)
    frame = summary.patient_features.features
    key = "patient_mean(slide_tile_mean(embedding_0))"
    assert frame[key].iloc[0] == expected[0, 0]
    frame.loc[0, key] = -1
    assert summary.patient_features.features[key].iloc[0] == expected[0, 0]
    assert summary.report["patients"][0]["features"][key] == expected[0, 0]
    assert summary.report["slides"][0]["observed"]["slide_tile_mean(embedding_0)"]["count"] == 1
    assert "pathology_aggregate_typed" in trace and "align_tile_embeddings_typed" in trace


def test_patch_buffers_masks_and_iterator_snapshot(trace, monkeypatch, tmp_path):
    p = rad.pathology
    image = np.arange(32 * 48 * 3, dtype=np.uint8).reshape(32, 48, 3)[:, ::-1, :]
    expected = image.copy()
    raster = p.from_array(image)
    settings = dict(patient_id="P", slide_id="S", source="synthetic", patch_size=(24, 32))
    stream = p.tile_image(image, **settings)
    image.fill(12)
    raster.array.fill(23)
    np.testing.assert_array_equal(raster.array, expected)
    first, second = list(stream)
    assert first.image.array.dtype == np.uint8
    np.testing.assert_array_equal(first.image.array, expected[:, :24, :])
    np.testing.assert_array_equal(second.image.array, expected[:, 24:, :])
    assert p.Patch(first.to_dict()).to_dict() == first.to_dict()
    # Decode a PNG through the native reader and direct file-to-tile route.
    path = tmp_path / "sample.png"
    from PIL import Image

    Image.fromarray(expected).save(path)
    np.testing.assert_array_equal(p.read_image(path).array, expected)
    np.testing.assert_array_equal(
        next(p.tile_image(path, **settings)).image.array, first.image.array
    )
    monkeypatch.setattr(p.Patch, "to_dict", lambda *args: pytest.fail("Unexpected pixel export"))
    monkeypatch.setattr(
        p.RasterImage, "to_dict", lambda *args: pytest.fail("Unexpected raster export")
    )
    measured = next(p.qc_patches([first]))
    qc = measured.qc
    assert type(qc["tissue_mask"]) is list and len(qc["tissue_mask"]) == 24 * 32
    qc["tissue_mask"].clear()
    assert len(measured.qc["tissue_mask"]) == 24 * 32
    edges = json.loads((GOLDEN / "pathology_inputs.json").read_text())["fixed_edges"]
    selection = np.ones((32, 48), dtype=bool)[:, ::2]
    assert p.color_features(measured, config={"fixed_edges": edges}, tissue_mask=selection)
    labels = np.arange(32 * 24, dtype=np.uint16).reshape(32, 24)[:, ::-1] % 2
    assert p.annotation_coverage(labels, classes=[0, 1])
    assert (
        p.object_features(labels, kind="semantic", connectivity=4, tile=first)["object_count"] == 12
    )
    assert trace.count("pathology_masks_typed") == 2 and trace.count("pathology_patch_typed") == 2
    assert "pathology_raster_typed" in trace and "pathology_tiles_typed" in trace


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_gray_memory_is_independent_and_preserves_axes(dtype, trace):
    array = np.array([[0, 1, 2], [3, 4, np.iinfo(dtype).max]], dtype=dtype)
    p = rad.pathology
    image = p.from_array(array.T)
    candidate = next(
        p.tile_image(image, patient_id="P", slide_id="S", source="test", patch_size=(2, 3))
    )
    assert candidate.image.array.dtype == dtype
    np.testing.assert_array_equal(candidate.image.array, array.T)
    assert image.to_dict() == candidate.image.to_dict()
    settings = dict(
        profile="python_golden_v1",
        discretization=dict(method="fixed_count", count=8),
        aggregation="direction_mean",
        gldm_alpha=0,
        voxel_array_shift=0.0,
    )
    values = p.texture_features(candidate, config=settings)
    assert values["original_firstorder_Mean"] == pytest.approx(array.mean())


def _prediction(ids, scores, regression=False):
    rows = [
        dict(
            sample_id=id_,
            tile_id=id_,
            slide_id="A",
            patient_id="P1",
            cohort="test",
            training_source="holdout",
            fold=None,
            probabilities=[] if regression else [1 - v, v],
            value=v if regression else None,
        )
        for id_, v in zip(ids, scores)
    ]
    return dict(
        task="regression" if regression else "binary",
        unit="tile",
        classes=[] if regression else ["negative", "positive"],
        rows=rows,
    )


def _overlay_info(stream):
    blocks = list(stream)
    assert blocks and all(b["coverage"].dtype == np.uint64 for b in blocks)
    for block in blocks:
        assert block["values"].dtype == np.float64
        assert block["missing"].dtype == bool
        assert block["alpha"].dtype == np.uint8
        assert block["values"].shape == (block["height"], block["width"])
        np.testing.assert_array_equal(np.isnan(block["values"]), block["missing"])
    return blocks


def test_full_score_sources_and_versioned_overlay_digest(tile_inputs, trace, tmp_path):
    table, overlay = tile_inputs
    p = rad.pathology
    matrix = np.array([[0.2, np.nan], [0.8, 2], [1, 3]])
    ids = overlay["score_ids"]
    scores = np.array(overlay["scores"])
    common = dict(canvas=overlay["canvas"], block_size=overlay["block_size"])
    features = rad.interop.from_arrays(matrix, tile_ids=["A1", "A2", "A3"], tiles=table)
    canonical = p.rasterize_predictions(features, tile_ids=ids, scores=scores, **common)
    digest = canonical._provenance["input_configuration_sha256"]
    assert canonical._provenance["digest_format"] == "radiomics.overlay.typed.v1"
    reference = _overlay_info(canonical)
    for source in (
        dict(feature="embedding_0", slide_id="A"),
        dict(predictions=_prediction(ids, scores.tolist()), slide_id="A", class_name="positive"),
        dict(
            predictions=rad.PredictionTable(_prediction(ids, scores.tolist(), True)), slide_id="A"
        ),
    ):
        actual = _overlay_info(p.rasterize_predictions(features, **source, **common))
        assert len(reference) == len(actual)
        for block, other in zip(reference, actual):
            for k in block:
                np.testing.assert_equal(block[k], other[k])
    original = p.rasterize_predictions(features.to_dict(), tile_ids=ids, scores=scores, **common)
    assert original.save(tmp_path / "out")["provenance"]["input_configuration_sha256"] == digest
    matrix[0, 1] = 0  # Changing only a missing flag must change the digest.
    changed = rad.interop.from_arrays(matrix, tile_ids=["A1", "A2", "A3"], tiles=table)
    for modified, replacement in ((changed, scores), (features, scores + 0.01)):
        updated = p.rasterize_predictions(modified, tile_ids=ids, scores=replacement, **common)
        assert updated._provenance["input_configuration_sha256"] != digest
    with pytest.raises(ValueError, match="real numeric"):
        p.rasterize_predictions(features, tile_ids=ids, scores=[True, 0.8], **common)
    bad = _prediction(ids, scores.tolist())
    bad["rows"][0]["patient_id"] = "wrong"
    with pytest.raises(ValueError, match="patient"):
        p.rasterize_predictions(features, bad, slide_id="A", class_name="positive", **common)
    assert trace.count("pathology_overlay_typed") >= 7


def test_asymmetric_shapes_and_native_errors_do_not_retry(native_backend, tile_inputs, monkeypatch):
    monkeypatch.setattr(
        native_backend,
        "align_tile_embeddings",
        lambda *args: pytest.fail("Invalid typed input retried"),
    )
    table, _ = tile_inputs
    base = rad.TileTable(table)
    with pytest.raises(ValueError, match="contiguous"):
        native_backend.align_tile_embeddings_typed(
            base._handle,
            ["A1", "A2", "A3"],
            np.arange(6, dtype=np.float64).reshape(2, 3).T,
            ["f", "g"],
        )
    with pytest.raises(ValueError, match="infinity"):
        native_backend.align_tile_embeddings_typed(
            base._handle, ["A1", "A2", "A3"], np.array([[1.0], [np.inf], [3.0]]), ["f"]
        )
    with pytest.raises(ValueError, match="zero"):
        rad.TileTable(
            dict(
                table,
                feature_names=["x"],
                features=dict(rows=3, cols=1, values=[1, 2, 3], missing=[True, False, False]),
            )
        )
    with pytest.raises(ValueError, match="shape"):
        native_backend.validate_tile_table_typed(
            "{}", np.zeros((3, 2)), np.zeros((2, 3), dtype=bool)
        )
    with pytest.raises(ValueError, match="shape"):
        raster = rad.pathology.from_array(np.zeros((3, 4), dtype=np.uint8))
        native_backend.pathology_patch_typed(raster._handle, "{}", np.zeros((4, 3), dtype=bool))
    with pytest.raises(ValueError, match="ID sets"):
        rad.interop.from_arrays([[1], [2], [3]], tile_ids=["A1", "A2", "other"], tiles=base)


def test_old_methods_preserve_full_public_schema(native_backend, monkeypatch, tile_inputs):
    table, overlay = tile_inputs
    p = rad.pathology

    def run():
        typed = rad.interop.from_arrays(
            [[1, None], [2, 3], [3, 4]], tile_ids=["A1", "A2", "A3"], tiles=table
        )
        aggregates = p.aggregate(typed, patient_stats=["mean"])
        image = np.arange(48, dtype=np.uint8).reshape((4, 4, 3))
        patches = p.tile_image(
            image, patient_id="P", slide_id="S", source="test", patch_size=(2, 2)
        )
        first = next(p.qc_patches(patches))
        stream = p.rasterize_predictions(
            typed, tile_ids=overlay["score_ids"], scores=overlay["scores"], canvas=overlay["canvas"]
        )
        state = [
            typed.to_dict(),
            typed.provenance,
            aggregates.report,
            aggregates.patient_features.to_dict(),
            aggregates.slide_features.to_dict(),
            first.to_dict(),
            first.qc,
        ]
        return copy.deepcopy(state), _overlay_info(stream)

    current, blocks = run()
    for method in METHODS:
        monkeypatch.delattr(native_backend, method)
    prior, old_blocks = run()
    assert current == prior
    assert len(blocks) == len(old_blocks)
    for block, old in zip(blocks, old_blocks):
        assert block.keys() == old.keys()
        for key, value in block.items():
            np.testing.assert_equal(value, old[key])
