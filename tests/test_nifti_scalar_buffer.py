"""Read every supported NIfTI scalar layout through the public API."""

import gzip
import struct

import numpy as np
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")


@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize("slope", [0.0, -1.5])
@pytest.mark.parametrize(
    "code,kind",
    [
        (2, "B"),
        (256, "b"),
        (512, "H"),
        (4, "h"),
        (768, "I"),
        (8, "i"),
        (1280, "Q"),
        (1024, "q"),
        (16, "f"),
        (64, "d"),
    ],
)
def test_scalar_buffer_preserves_order_endianness_and_scaling(tmp_path, code, kind, slope, endian):
    bits = struct.calcsize(kind) * 8
    if kind in ("f", "d"):
        values = [-2.25, -0.0, 0.5, 1.0, 3.25, 15.0]
    elif kind.isupper():
        values = [0, 1, 2, 3, 5, 2**bits - 1]
    else:
        values = [-(2 ** (bits - 1)), -3, 0, 1, 5, 2 ** (bits - 1) - 1]
    header = bytearray(352)
    struct.pack_into(endian + "i", header, 0, 348)
    struct.pack_into(endian + "8h", header, 40, 2, 3, 2, 1, 1, 1, 1, 1)
    struct.pack_into(endian + "2h", header, 70, code, bits)
    struct.pack_into(endian + "8f", header, 76, *([1.0] * 8))
    struct.pack_into(endian + "3f", header, 108, 352.0, slope, 2.25)
    header[123] = 2
    header[344:348] = b"n+1\x00"
    path = tmp_path / "scalar.nii.gz"
    path.write_bytes(gzip.compress(bytes(header) + struct.pack(endian + "6" + kind, *values)))
    expected = np.asarray(values, dtype=np.float64).reshape(2, 3)
    if slope:
        expected = expected * slope + 2.25
    np.testing.assert_array_equal(rad.image.read_nifti(path).array, expected)
