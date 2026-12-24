"""Offline simulations and explicitly selected, local public research inputs."""


def public_brain_mri(directory):
    """Measure Jun Cheng Figshare 1512427 v8 from a local, authorized copy.

    Place the four original ZIPs, cvind.mat and README 2024.txt in directory.
    No download occurs. Validate the fixed patient folds with cohort.validate(output).
    """
    from ._public_mri import load

    return load(directory)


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


def multicenter(seed=42, *, per_center=48, dimensions=12):
    """Synthetic sites with location/variance effects and balanced within-site holdout."""
    import numpy as np
    import pandas as pd

    if per_center < 8 or dimensions < 2:
        raise ValueError("Use at least eight records per center and two measurements.")
    rng = np.random.default_rng(seed)
    n = 3 * per_center
    site = np.repeat(np.arange(3), per_center)
    age = rng.uniform(32, 80, n)
    sex = rng.integers(0, 2, n)
    biology = rng.normal(size=(n, dimensions))
    effects = (age[:, None] - 52) / 18 + sex[:, None] * 0.45
    shifts = rng.normal(size=(3, dimensions)) * 1.2
    observed = (
        biology * np.exp(rng.normal(0, 0.25, size=shifts.shape))[site] + shifts[site] + effects
    )
    frame = pd.DataFrame(observed, columns=[f"rad_{j:03}" for j in range(dimensions)])
    frame["center"] = np.asarray(["A", "B", "C"])[site]
    frame["age"] = age
    frame["sex"] = np.where(sex, "F", "M")
    frame["patient_id"] = [f"SIM-{i:04d}" for i in range(n)]
    frame["split"] = np.where(np.arange(n) % per_center < per_center * 0.75, "train", "val")
    frame["outcome"] = (biology[:, 0] + biology[:, 1] + rng.normal(size=n) > 0).astype(int)
    frame.attrs["ov_radiomics_synthetic"] = True
    return frame
