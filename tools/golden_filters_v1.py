"""Generate independent, synthetic PyRadiomics 3.0.1 filter observations."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pywt
import radiomics
import scipy
import SimpleITK as sitk
import skimage
import trimesh
from radiomics import featureextractor


def reference_case(name, shape, spacing, seed, label, settings, image_types, count):
    z, y, x = np.indices(shape)
    rng = np.random.default_rng(seed)
    values = rng.normal(0, 7, size=shape) + x * 0.8 - y * 0.7 + z * 0.4
    # Keep a nonsymmetric, disconnected ROI on both odd and even image grids.
    roi = (x + 2 * y + z) % 5 != 0
    roi &= (x >= 1) & (x <= 6) & (y < 6) & (z != 1)
    labels = (label * roi).astype(np.uint8)
    volume = sitk.GetImageFromArray(values)
    volume.SetSpacing(spacing)
    mask = sitk.GetImageFromArray(labels)
    mask.CopyInformation(volume)
    extractor = featureextractor.RadiomicsFeatureExtractor(additionalInfo=False, **settings)
    extractor.disableAllImageTypes()
    for kind, params in image_types.items():
        extractor.enableImageTypeByName(kind, customArgs=params)
    observations = extractor.execute(volume, mask, label=label)
    if len(observations) != count:
        raise ValueError(f"{name} returned {len(observations)}, expected {count} features.")
    return dict(
        name=name,
        shape_zyx=shape,
        spacing_xyz=spacing,
        image=values.ravel().tolist(),
        mask=labels.ravel().tolist(),
        roi_label=label,
        settings=settings,
        image_types=image_types,
        features={k: float(v) for k, v in sorted(observations.items())},
    )


def generate():
    if radiomics.__version__.lstrip("v") != "3.0.1":
        raise RuntimeError("Use the public PyRadiomics 3.0.1 reference environment.")
    radiomics.setVerbosity(logging.ERROR)
    source = Path(radiomics.__file__).parent
    return dict(
        software={
            "PyRadiomics": radiomics.__version__,
            "NumPy": np.__version__,
            "SimpleITK": sitk.Version_VersionString(),
            "PyWavelets": pywt.__version__,
            "scipy": scipy.__version__,
            "scikit-image": skimage.__version__,
            "trimesh": trimesh.__version__,
        },
        reference_source_sha256={
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ("featureextractor.py", "imageoperations.py")
        },
        cases=[
            reference_case(
                "all",
                (7, 8, 9),
                (0.8, 1.2, 2.3),
                2727,
                1,
                dict(binWidth=3.25, voxelArrayShift=0),
                dict(
                    Original={},
                    Wavelet=dict(wavelet="coif1", level=1),
                    LoG=dict(sigma=[1.0, 2.0, 3.0]),
                    Square={},
                    SquareRoot={},
                    Logarithm={},
                    Exponential={},
                    Gradient={},
                    LBP2D={},
                    LBP3D={},
                ),
                1967,
            ),
            reference_case(
                "multiscale",
                (8, 7, 10),
                (1.5, 1.5, 1.5),
                7755,
                3,
                dict(binWidth=2.4, voxelArrayShift=6),
                dict(
                    Original={},
                    Wavelet=dict(wavelet="db2", level=2),
                    LoG=dict(sigma=[0.8, 2.5]),
                ),
                1688,
            ),
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.dumps(generate(), indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
