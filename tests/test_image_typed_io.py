"""Volume preparation uses detached typed arrays and keeps the old dictionary contract."""

import json
from pathlib import Path

import numpy as np
import pytest

import ov_radiomics as rad
from ov_radiomics import _native_common as common
from ov_radiomics._backend import resolve_backend
from ov_radiomics.errors import AlignmentError, GeometryError, InputOutputError, InvalidInputError

pytestmark = pytest.mark.usefixtures("native_backend")
FIXTURE = Path(__file__).resolve().parents[1] / "golden" / "ibsi_digital_v1"


def volumes(ndim):
    shape = (4, 5, 6) if ndim == 3 else (5, 6)
    raw = np.arange(np.prod(shape), dtype="float64").reshape(shape)
    image = rad.image.from_array(
        raw * 1.25 - 8, affine=np.diag([0.75, 1.5, 2.0, 1.0]), spatial_unit="mm"
    )
    labels = np.zeros(shape, dtype="uint32")
    labels[..., 1:4, 2:5] = 3
    labels.flat[0] = 8
    mask = rad.mask.from_array(labels, geometry=image.geometry)
    return image, mask


def exercise(image, mask, reference):
    spacing = list(np.linalg.norm(reference.affine[:3, :3], axis=0))
    spacing[0] *= 0.75
    con = 6 if reference.array.ndim == 3 else 4
    selected = rad.mask.select_labels(mask, [3])
    matched = rad.image.resample_spacing(image, spacing, interpolation="linear")
    normalized, fit = rad.image.normalize(
        image, method="zscore", statistics="roi", mask=selected, return_transform=True
    )
    return [
        selected,
        matched,
        normalized,
        rad.image.normalize(image, method="min_max", statistics="whole_image"),
        rad.image.resample_like(image, matched, interpolation="nearest", outside=-4.0),
        rad.mask.resample_like(mask, matched, outside=5),
        rad.image.clip_range(image, -2, 10),
        rad.image.clip_percentile(image, 0.25, 0.75, statistics="roi", mask=selected),
        rad.image.clip_percentile(image, 0.25, 0.75, statistics="whole_image"),
        rad.mask.resegment(image, selected, lower=1, upper=95),
        rad.mask.dilate_voxels(mask, iterations=1, connectivity=con),
        rad.mask.largest_component(mask, connectivity=con),
        rad.mask.peritumoral_ring(selected, inner_mm=0, outer_mm=1.6),
        rad.mask.peritumoral_ring(selected, inner_mm=-1, outer_mm=1.6, organ_mask=mask),
    ], fit


@pytest.mark.parametrize("ndim", [2, 3])
def test_legacy_and_typed_preparation_are_identical_without_retry(monkeypatch, ndim):
    image, mask = volumes(ndim)
    native = resolve_backend("rust")
    with monkeypatch.context() as original:
        original.delattr(native, "image_operation_typed")
        reference, fit = exercise(image.to_dict(), mask.to_dict(), image)

    def no_flat_request(*args, **kwargs):
        raise AssertionError("Image buffers must stay out of the JSON request.")

    monkeypatch.setattr(common, "request", no_flat_request)
    sample = rad.ImageSample(dict(sample_id="example", patient_id="demo"), image, mask)
    for im, m in ((image, mask), (sample.image, sample.mask)):
        observed, transform = exercise(im, m, image)
        assert transform == fit
        for a, b in zip(observed, reference):
            assert a.to_dict() == b.to_dict()
            snapshot = a.array
            snapshot[:] = 0
            np.testing.assert_array_equal(a.array, b.array)
    with pytest.raises(InvalidInputError):
        rad.image.clip_range(image, 30, 10)


def test_read_nifti_uses_owned_typed_values_and_preserves_independent_views(monkeypatch, tmp_path):
    native = resolve_backend("rust")
    for kind, name, reader in (
        ("image", "read_nifti", rad.image.read_nifti),
        ("mask", "read_mask", rad.mask.read_nifti),
    ):
        path = FIXTURE / (kind + ".nii.gz")
        legacy = common.request(name, path=str(path))
        with monkeypatch.context() as m:
            m.delattr(native, "read_nifti_typed")
            assert reader(path).to_dict() == legacy
        with monkeypatch.context() as m:
            m.setattr(common, "request", lambda *_a, **_k: pytest.fail("Unexpected flat read."))
            direct = reader(path)
            assert direct.to_dict() == legacy
            data = direct.array
            data[:] = 18
            assert direct.to_dict() == legacy
            with pytest.raises(InputOutputError):
                reader(tmp_path / "absent.nii.gz")


def test_intensity_mask_uses_typed_labels_and_preserves_serialization(monkeypatch):
    image, mask = volumes(3)
    sample = rad.ImageSample(dict(sample_id="s", patient_id="p"), image, mask)
    labels = rad.mask.resegment(sample.image, sample.mask, lower=15, upper=97)
    config = dict(
        profile="python_original93_v1",
        aggregation="direction_mean",
        gldm_alpha=0,
        voxel_array_shift=0.0,
        discretization={"method": "fixed_count", "count": 8},
    )
    config_json = common.encode_json(
        dict(config=config, roi_label=3, intensity_mask=labels.to_dict())
    )
    expected = json.loads(sample._owned_arrays.extract(config_json))
    actual = sample.extract(config, roi_label=3, intensity_mask=labels)
    received = actual.features.iloc[0].drop("ID")
    assert set(received.index) == set(expected)
    np.testing.assert_allclose(
        received.to_numpy(dtype=float),
        np.array([float(expected[k]) for k in received.index]),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    recorded = []

    def audit(value):
        if isinstance(value, dict):
            assert "labels" not in value
        recorded.append(value)
        return original(value)

    original = common.encode_json
    monkeypatch.setattr(common, "encode_json", audit)
    sample.extract(config, roi_label=3, intensity_mask=labels)
    assert any(isinstance(v, dict) and "config" in v for v in recorded)
    with pytest.raises(InvalidInputError, match="only one"):
        sample._owned_arrays.extract(config_json, labels.array, json.dumps(labels.geometry))
    with pytest.raises(InvalidInputError, match="both"):
        sample._owned_arrays.extract(
            common.encode_json(dict(config=config, roi_label=3)), labels.array
        )
    with pytest.raises(InvalidInputError, match="shape"):
        sample._owned_arrays.extract(
            common.encode_json(dict(config=config, roi_label=3)),
            labels.array.reshape((5, 4, 6)),
            json.dumps(labels.geometry),
        )


def test_typed_buffer_roles_layout_shapes_and_invalid_geometry_are_checked():
    image, mask = volumes(3)
    action = resolve_backend("rust").image_operation_typed
    params = dict(operation="image_clip_range", image=image.geometry, lower=-10.0, upper=50.0)
    payload = json.dumps(params)
    with pytest.raises(InvalidInputError, match="shape"):
        action(payload, image.array.reshape(5, 4, 6))
    with pytest.raises(ValueError, match="contiguous"):
        action(payload, image.array[:, :, ::-1])
    unaligned = np.ndarray(
        image.array.shape, dtype=np.float64, buffer=bytearray(image.array.nbytes + 1), offset=1
    )
    assert unaligned.flags.c_contiguous and not unaligned.flags.aligned
    with pytest.raises(ValueError, match="aligned"):
        action(payload, unaligned)
    with pytest.raises(ValueError, match="aligned"):
        resolve_backend("rust").intensity_transform(unaligned, "square")
    with pytest.raises(TypeError):
        action(payload, image.array.astype(np.int32))
    with pytest.raises(InvalidInputError, match="unexpected"):
        action(payload, image.array, mask.array)
    with pytest.raises(InvalidInputError, match="buffers"):
        action(payload, None, mask.array)
    broken = image.geometry
    broken["affine"][0][0] = 0.0
    with pytest.raises(GeometryError):
        action(json.dumps(dict(params, image=broken)), image.array)
    wrong = image.geometry
    wrong["affine"][0][3] = 123.0
    other = rad.mask.from_array(mask.array, geometry=wrong)
    with pytest.raises(AlignmentError):
        rad.mask.resegment(image, other, lower=0, upper=10)


def test_preparation_reconstructs_shared_wrappers_without_serializing_voxels(monkeypatch):
    from ov_radiomics._preparation import prepare_sample

    image, mask = volumes(3)
    sample = rad.ImageSample(dict(sample_id="s", patient_id="p"), image, mask)
    original = common.request

    def inspect_call(operation, **kw):
        if operation.startswith(("mask_", "image_")) or operation == "validate_image_sample":
            raise AssertionError(operation)
        return original(operation, **kw)

    monkeypatch.setattr(common, "request", inspect_call)
    result = prepare_sample(
        sample,
        3,
        [
            dict(operation="clip_percentile", lower=0.1, upper=0.9, statistics="roi"),
            dict(operation="normalize", method="zscore", statistics="roi"),
        ],
    )
    assert abs(result.image.array[result.mask.array == 3].mean()) < 1e-10
    np.testing.assert_array_equal(result.mask.array, mask.array)
    assert not result.mask.array.flags.writeable
    with pytest.raises(ValueError):
        result.image.array.setflags(write=True)


def test_custom_serializer_reaches_legacy_operations():
    image, mask = volumes(3)

    class NewImage(rad.ImageVolume):
        def to_dict(self):
            d = super().to_dict()
            d["values"] = [2.0] * len(d["values"])
            return d

    adjusted = NewImage(image.to_dict())
    assert (rad.image.clip_range(adjusted, 0, 3).array == 2).all()
    assert (rad.mask.resegment(adjusted, mask, lower=2, upper=2).array == mask.array).all()
