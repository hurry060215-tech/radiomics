"""Freeze model-independent PyRadiomics 3.0.1 observations on synthetic images.

Run with the reference interpreter. This script does not import ov_radiomics.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import radiomics
import SimpleITK as sitk
from radiomics import featureextractor

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm")


def inputs():
    z, y, x = np.indices((5, 6, 7))
    irregular = ((x - 3) ** 2 + (y - 2.5) ** 2 + (z - 2) ** 2 < 10) & ((x + 3 * y + z) % 7 != 0)
    yield (
        "anisotropic_irregular",
        (x * 13 - y * 7 + z * 17 + x * y * z) % 55 - 27,
        irregular,
        (0.8, 1.25, 2.5),
        4,
        0,
    )
    yield (
        "disconnected_gray_levels",
        np.choose((x + 2 * y + 3 * z) % 4, [-18, -2, 11, 37]),
        (x <= 4) & (y >= 1) & (z != 2),
        (1.5, 2, 0.75),
        3,
        7,
    )
    yield (
        "flat",
        np.full(x.shape, 9),
        (x >= 1) & (x < 6) & (y >= 1) & (y < 5) & (z < 4),
        (1, 1, 1),
        2,
        0,
    )

    # This directional occupancy pattern includes zero marginals and repeated
    # eigenvalues in its rank-deficient GLCMs.
    rng = np.random.default_rng(22)
    shape = (4, 6, 6)
    image = rng.integers(0, 27, size=shape).astype(float)
    mask = rng.random(shape) > 0.42
    mask[0, 0, 0] = False
    yield "low_rank_directional", image, mask, (0.75, 1.07, 2.056), 1, 0


def statistical_inputs():
    yield from inputs()
    y, x = np.indices((8, 9))
    yield (
        "planar_2d",
        (7 * x + 11 * y + x * y) % 47 - 15,
        ((x >= 1) & (x < 8) & (y > 0) & (y < 7) & ((x + 2 * y) % 6 != 0)),
        (0.7, 2.0),
        4,
        3,
    )


def shape_inputs():
    yield from inputs()
    z, y, x = np.indices((5, 6, 7))
    yield "single_layer", 2 * x + y, (z == 2) & (x < 5) & (y > 0), (0.65, 1.75, 2.25), 2, 0
    border = ((x < 5) & (y < 5) & (z < 4)) & ~((x == 2) & (y == 2) & (z == 2))
    yield "touching_boundary_and_cavity", x + y + z, border, (1.5, 0.8, 2.0), 3, 0


def generate(shape_only=False):
    if radiomics.__version__.lstrip("v") != "3.0.1":
        raise RuntimeError("Use the public PyRadiomics 3.0.1 reference environment.")
    observations = []
    families = ("shape",) if shape_only else FAMILIES
    for name, image, mask, spacing, width, shift in (
        shape_inputs() if shape_only else statistical_inputs()
    ):
        image = image.astype(np.float64)
        mask = mask.astype(np.uint8)
        si, sm = sitk.GetImageFromArray(image), sitk.GetImageFromArray(mask)
        si.SetSpacing(spacing)
        sm.CopyInformation(si)
        calc = featureextractor.RadiomicsFeatureExtractor(
            binWidth=width, voxelArrayShift=shift, additionalInfo=False
        )
        calc.disableAllFeatures()
        for family in families:
            calc.enableFeatureClassByName(family)
        values = {
            k: float(v)
            for k, v in calc.execute(si, sm, label=1).items()
            if k.startswith("original_")
        }
        if len(values) != (14 if shape_only else 93):
            raise ValueError("Unexpected reference count.")
        observations.append(
            dict(
                name=name,
                shape_zyx=list(image.shape),
                spacing_xyz=spacing,
                image=image.ravel().astype(int).tolist(),
                mask=mask.ravel().tolist(),
                bin_width=width,
                voxel_array_shift=shift,
                features=dict(sorted(values.items())),
            )
        )
    sources = Path(radiomics.__file__).parent
    extra = {}
    if shape_only:
        # The C extension is queried only to generate small reference data.
        from radiomics import cShape

        topology = []
        spacing_zyx = np.array([2.25, 1.5, 0.75], dtype=float)
        for bits in range(1, 256):
            mask = np.zeros((4, 4, 4), dtype=np.int8)
            for index in range(8):
                z, y, x = np.unravel_index(index, (2, 2, 2))
                mask[1 + z, 1 + y, 1 + x] = (bits >> index) & 1
            # Match the public extractor's tight ROI crop followed by a one-voxel halo.
            occupied = np.where(mask)
            cropped = mask[tuple(slice(int(a.min()), int(a.max()) + 1) for a in occupied)]
            padded = np.pad(cropped, 1).astype(np.int8)
            area, volume, diameters = cShape.calculate_coefficients(padded, spacing_zyx)
            topology.append([area, volume, *diameters])
        extra = dict(
            binary_cube_spacing_xyz=spacing_zyx[::-1].tolist(),
            binary_cube_fields=[
                "SurfaceArea",
                "MeshVolume",
                "Maximum2DDiameterSlice",
                "Maximum2DDiameterColumn",
                "Maximum2DDiameterRow",
                "Maximum3DDiameter",
            ],
            binary_cubes=topology,
        )
    return dict(
        **extra,
        software={
            "PyRadiomics": radiomics.__version__,
            "NumPy": np.__version__,
            "SimpleITK": sitk.Version_VersionString(),
        },
        reference_source_sha256={
            f: hashlib.sha256((sources / f).read_bytes()).hexdigest()
            for f in [family + ".py" for family in families]
        },
        cases=observations,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shape-only", action="store_true")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        json.dump(generate(shape_only=args.shape_only), out, indent=2, allow_nan=False)
        out.write("\n")
