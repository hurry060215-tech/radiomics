"""Small deterministic examples. No network, filesystem or patient data is required."""


def phantom(seed=42):
    """Return a 3D CT-like synthetic sample with a known millimetre grid and label 1."""
    import numpy as np

    from . import image, mask
    from ._types import ImageSample

    z, y, x = np.indices((12, 18, 20))
    region = ((x - 10) / 6) ** 2 + ((y - 9) / 5) ** 2 + ((z - 6) / 4) ** 2 <= 1
    values = np.random.default_rng(seed).normal(0, 7, region.shape) + 45 * region + 2 * z
    volume = image.from_array(
        values, affine=np.diag([0.8, 0.8, 1.5, 1.0]), spatial_unit="millimeter"
    )
    return ImageSample(
        {"sample_id": "synthetic-image", "patient_id": "synthetic", "modality": "CT"},
        volume,
        mask.from_array(region, geometry=volume.geometry),
    )


def binary(seed=42):
    """Return a synthetic development cohort and three sites with two missing outcomes."""
    from .study import demo_cohort

    return demo_cohort(seed)


def survival():
    """Return synthetic right-censored follow-up data with a predefined holdout."""
    from .survival import demo_cohort

    return demo_cohort()
