"""Volume exchange with an explicit RAS millimetre grid and z,y,x arrays."""

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import image, mask
from ._series import from_dicom_series
from ._types import ImageSample, MaskVolume
from .dicom import convert_rtstruct, convert_seg
from .image import read_cohort
from .table import read_feature_table, read_study

__all__ = [
    "from_dicom_series",
    "convert_rtstruct",
    "convert_seg",
    "read_nifti_geometry",
    "read_image",
    "read_mask",
    "read_sample",
    "write_volume",
    "read_cohort",
    "read_feature_table",
    "read_study",
]

_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
_FORMATS = (".nrrd", ".mha", ".mhd", ".nii", ".nii.gz")


def _sitk():
    try:
        import SimpleITK
    except ImportError as exc:
        raise ImportError(
            "Install ov-radiomics[registration] for SimpleITK volume operations."
        ) from exc
    return SimpleITK


def _to_sitk(volume):
    sitk = _sitk()
    scale = {"millimeter": 1.0, "meter": 1000.0, "micron": 0.001}.get(volume.geometry["unit"])
    if scale is None:
        raise ValueError("Provide known physical units for volume exchange.")
    matrix = _LPS @ volume.affine
    matrix[:3, :] *= scale
    ndim = volume.geometry["ndim"]
    if ndim == 2 and (not np.allclose(matrix[2, :2], 0) or abs(matrix[2, 3]) > 1e-7):
        raise ValueError("An oblique plane requires a 3D grid.")
    axes = matrix[:ndim, :ndim]
    spacing = np.linalg.norm(axes, axis=0)
    direction = axes / spacing
    if not np.allclose(direction.T @ direction, np.eye(ndim), atol=1e-6, rtol=0):
        raise ValueError("A sheared image must be resampled to an orthogonal grid.")
    data = volume.array
    if not np.isfinite(data).all():
        raise ValueError("A finite scalar image is required.")
    result = sitk.GetImageFromArray(data)
    result.SetSpacing(spacing.tolist())
    result.SetOrigin(matrix[:ndim, 3].tolist())
    result.SetDirection(direction.ravel().tolist())
    return result


def _from_sitk(value, *, labels=False):
    sitk = _sitk()
    ndim = value.GetDimension()
    if value.GetNumberOfComponentsPerPixel() != 1 or ndim not in (2, 3):
        raise ValueError("Only scalar two- and three-dimensional volumes are supported.")
    matrix = np.eye(4)
    matrix[:ndim, :ndim] = np.asarray(value.GetDirection()).reshape(ndim, ndim) * value.GetSpacing()
    matrix[:ndim, 3] = value.GetOrigin()
    data = sitk.GetArrayFromImage(value)
    if np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError("A finite real scalar volume is required.")
    grid = image.from_array(data, affine=_LPS @ matrix, spatial_unit="mm")
    return mask.from_array(data, geometry=grid.geometry) if labels else grid


def read_nifti_geometry(path):
    """Read the native RAS grid, declared unit and diagnostics without decoding voxels."""
    from ._native_common import request

    return request("read_nifti_geometry", path=str(Path(path).resolve()))


def _read(path, labels):
    path = Path(path)
    if path.name.lower().endswith((".nii", ".nii.gz")):
        return (mask if labels else image).read_nifti(path)
    if not path.name.lower().endswith(_FORMATS):
        raise ValueError("Choose NIfTI, NRRD, MHA or MHD.")
    from ._sidecar import payload

    payload(path)
    return _from_sitk(_sitk().ReadImage(str(path)), labels=labels)


def read_image(path):
    """Read NIfTI natively, or a scalar NRRD/MetaImage with physical units in mm."""
    return _read(path, False)


def read_mask(path):
    """Read integer ROI labels without interpolation or rounding."""
    return _read(path, True)


def read_sample(image_path, mask_path, *, sample_id, patient_id, **metadata):
    """Require explicit record and patient identities, including for a single scan."""
    return ImageSample(
        dict(sample_id=sample_id, patient_id=patient_id, **metadata),
        read_image(image_path),
        read_mask(mask_path),
    )


def write_volume(volume, path):
    """Write a new volume. For detached MetaImage, publish the raw file before its header."""
    path = Path(path).resolve()
    if not path.name.lower().endswith(_FORMATS):
        raise ValueError("Choose NIfTI, NRRD, MHA or MHD.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    sitk = _sitk()
    value = _to_sitk(volume)
    if isinstance(volume, MaskVolume):
        value = sitk.Cast(value, sitk.sitkUInt32)
    with TemporaryDirectory(dir=path.parent) as folder:
        target = Path(folder) / path.name
        sitk.WriteImage(value, str(target), path.suffix.lower() != ".mhd")
        created = []
        try:
            for item in sorted(Path(folder).iterdir(), key=lambda p: p == target):
                new = path.parent / item.name
                try:
                    os.link(item, new)
                    created.append(new)
                except FileExistsError:
                    raise
                except OSError:
                    # Network filesystems may lack hard links. Exclusive creation
                    # retains the same no-overwrite and rollback guarantees.
                    with new.open("xb") as output:
                        created.append(new)
                        with item.open("rb") as source:
                            shutil.copyfileobj(source, output)
        except OSError:
            for created_file in reversed(created):
                created_file.unlink(missing_ok=True)
            raise
    return path
