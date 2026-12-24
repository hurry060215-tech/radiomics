"""Physical-space image preparation and reproducible registration using SimpleITK."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Sequence, Union

import numpy as np

from . import image, mask
from ._types import ImageSample, ImageVolume, MaskVolume
from .image import clip_percentile, clip_range, normalize, resample_like, resample_spacing
from .io import _sitk, _to_sitk

__all__ = [
    "clip_percentile",
    "clip_range",
    "normalize",
    "resample_like",
    "resample_spacing",
    "n4",
    "register",
    "Registration",
    "load_registration",
    "prepare",
]


def prepare(
    sample: ImageSample,
    *,
    spacing: Optional[Sequence[float]] = None,
    clip: Optional[tuple[float, float]] = None,
    normalization: Optional[str] = None,
    roi_label: int = 1,
    bias_correct: bool = False,
) -> ImageSample:
    """Apply ordered bias correction, resampling, range clipping and ROI normalization."""
    from ._preparation import prepare_sample

    if bias_correct:
        sample = ImageSample(sample.metadata, n4(sample.image, sample.mask), sample.mask)
    steps: list[dict[str, object]] = []
    if spacing is not None:
        steps.append(dict(operation="resample_spacing", spacing_mm=list(spacing)))
    if clip is not None:
        lower, upper = clip
        steps.append(dict(operation="clip_range", lower=lower, upper=upper))
    if normalization is not None:
        steps.append(dict(operation="normalize", method=normalization, statistics="roi"))
    return prepare_sample(sample, roi_label, steps)


def n4(volume, roi=None, *, iterations=(40, 30, 20), shrink=2, return_bias=False):
    """Correct a positive MR field; return the multiplicative bias field on request."""
    sitk = _sitk()
    if (
        not iterations
        or not all(type(i) is int and i > 0 for i in iterations)
        or type(shrink) is not int
        or shrink < 1
    ):
        raise ValueError("Use positive integer shrink and iteration counts.")
    src = sitk.Cast(_to_sitk(volume), sitk.sitkFloat32)
    if roi is None:
        selected = sitk.OtsuThreshold(src, 0, 1, 128)
    else:
        ImageSample({"sample_id": "n4", "patient_id": "grid"}, volume, roi)
        selected = sitk.Cast(_to_sitk(roi) > 0, sitk.sitkUInt8)
    selected_array = sitk.GetArrayViewFromImage(selected).astype(bool)
    if not selected_array.any() or np.any(volume.array[selected_array] <= 0):
        raise ValueError("N4 requires a nonempty mask with positive MR signal.")
    factors = [max(1, min(shrink, n // 4)) for n in src.GetSize()]
    work = sitk.Shrink(src, factors)
    target = sitk.Shrink(selected, factors)
    if not sitk.GetArrayViewFromImage(target).any():
        raise ValueError("N4 shrink removed the selected tissue. Use shrink=1.")
    operation = sitk.N4BiasFieldCorrectionImageFilter()
    operation.SetMaximumNumberOfIterations(list(iterations))
    operation.SetNumberOfThreads(1)
    operation.Execute(work, target)
    bias = sitk.GetArrayFromImage(sitk.Exp(operation.GetLogBiasFieldAsImage(src)))
    if not np.isfinite(bias).all() or np.any(bias <= 0):
        raise ValueError("N4 estimated an invalid bias field.")

    def original_grid(values):
        return image.from_array(values, affine=volume.affine, spatial_unit=volume.geometry["unit"])

    corrected = original_grid(volume.array / bias)
    return (corrected, original_grid(bias)) if return_bias else corrected


def _grid(volume):
    return {k: volume.geometry[k] for k in ("ndim", "shape", "affine", "unit")}


def _warp(volume, fixed, transform, *, outside=0.0):
    sitk = _sitk()
    is_mask = isinstance(volume, MaskVolume)
    source = _to_sitk(volume)
    result = sitk.Resample(
        source,
        _to_sitk(fixed),
        transform,
        sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear,
        0 if is_mask else float(outside),
        sitk.sitkUInt32 if is_mask else sitk.sitkFloat64,
    )
    array = sitk.GetArrayFromImage(result)
    if is_mask:
        return mask.from_array(array, geometry=fixed.geometry)
    return image.from_array(array, affine=fixed.affine, spatial_unit=fixed.geometry["unit"])


def _quality(fixed, warped, support, reference_roi, warped_roi):
    valid = support.array.astype(bool)
    a, b = fixed.array[valid], warped.array[valid]
    ncc = None
    mi = None
    if len(a) > 1 and a.std() > 0 and b.std() > 0:
        ncc = float(np.corrcoef(a, b)[0, 1])
        counts = np.histogram2d(a, b, bins=32)[0]
        observed = counts / counts.sum()
        expected = observed.sum(axis=0)[None, :] * observed.sum(axis=1)[:, None]
        use = observed > 0
        mi = float(np.sum(observed[use] * np.log(observed[use] / expected[use])))
    result = dict(overlap_fraction=float(valid.mean()), correlation=ncc, mutual_information=mi)
    if reference_roi is not None and warped_roi is not None:
        x, y = reference_roi.array > 0, warped_roi.array > 0
        denom = int(x.sum() + y.sum())
        result["foreground_dice"] = float(2 * np.count_nonzero(x & y) / denom) if denom else None
    return result


@dataclass
class Registration:
    """A transform maps fixed physical coordinates to the moving image's coordinates."""

    transform: object
    fixed: ImageVolume
    source_geometry: dict
    image: ImageVolume
    mask: Optional[MaskVolume]
    qc: dict

    def propagate(self, volume, *, outside=0.0):
        """Apply a fitted transformation on its declared grid. Masks use nearest neighbor."""
        if _grid(volume) != self.source_geometry:
            raise ValueError("The supplied volume is on another moving grid.")
        return _warp(volume, self.fixed, self.transform, outside=outside)

    def plot(self):
        from matplotlib.figure import Figure

        fig = Figure(figsize=(10, 3.5), constrained_layout=True)
        data = self.fixed.array
        aligned = self.image.array
        z = (
            int(np.argmax((self.mask.array > 0).sum(axis=(1, 2))))
            if self.mask is not None
            else len(data) // 2
        )
        for ax, title, plane in zip(
            fig.subplots(1, 3), ("Fixed", "Registered", "Overlay"), (data[z], aligned[z], data[z])
        ):
            ax.imshow(plane, origin="lower", cmap="gray")
            if title == "Overlay":
                ax.imshow(aligned[z], origin="lower", cmap="magma", alpha=0.38)
                if self.mask is not None and np.ptp(self.mask.array[z]) > 0:
                    ax.contour(self.mask.array[z] > 0, levels=[0.5], colors=["#7fffd4"])
            ax.set_title(title)
            ax.set_axis_off()
        return fig

    def save(self, folder):
        from .io import write_volume

        path = Path(folder)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "registration"
            stage.mkdir()
            _sitk().WriteTransform(self.transform, str(stage / "transform.tfm"))
            write_volume(self.image, stage / "registered.nii.gz")
            if self.mask is not None:
                write_volume(self.mask, stage / "mask.nii.gz")
            meta = dict(
                schema=1,
                fixed_grid=_grid(self.fixed),
                moving_grid=self.source_geometry,
                qc=self.qc,
                transform_sha256=hashlib.sha256((stage / "transform.tfm").read_bytes()).hexdigest(),
            )
            (stage / "registration.json").write_text(
                json.dumps(meta, indent=2, allow_nan=False), encoding="utf8"
            )
            self.plot().savefig(stage / "overlay.png", dpi=150)
            stage.rename(path)
        return path


def load_registration(
    folder: Union[str, Path],
    fixed: ImageVolume,
    moving: ImageVolume,
    *,
    moving_mask: Optional[MaskVolume] = None,
) -> Registration:
    """Reload a physical transform with exact original reference and source grid checks."""
    path = Path(folder)
    record = json.loads((path / "registration.json").read_text(encoding="utf8"))
    if (
        record.get("schema") != 1
        or record["fixed_grid"] != _grid(fixed)
        or record["moving_grid"] != _grid(moving)
    ):
        raise ValueError("The fitted registration grids do not match the provided volumes.")
    if hashlib.sha256((path / "transform.tfm").read_bytes()).hexdigest() != record.get(
        "transform_sha256"
    ):
        raise ValueError("Saved transform checksum mismatch.")
    tx = _sitk().ReadTransform(str(path / "transform.tfm"))
    if moving_mask is not None and _grid(moving_mask) != _grid(moving):
        raise ValueError("The mask is on another moving grid.")
    return Registration(
        tx,
        fixed,
        _grid(moving),
        _warp(moving, fixed, tx, outside=record["qc"]["outside"]),
        None if moving_mask is None else _warp(moving_mask, fixed, tx),
        record["qc"],
    )


def register(
    fixed: ImageVolume,
    moving: ImageVolume,
    *,
    moving_mask: Optional[MaskVolume] = None,
    fixed_mask: Optional[MaskVolume] = None,
    method: str = "rigid",
    metric: str = "mutual_information",
    iterations: int = 100,
    mesh_size: int = 4,
    outside: float = 0.0,
) -> Registration:
    """Register two scalar 3D volumes. Masks are used for QC and propagation, not optimization."""
    sitk = _sitk()
    if method not in ("rigid", "affine", "bspline") or metric not in (
        "mutual_information",
        "correlation",
        "mean_squares",
    ):
        raise ValueError("Use rigid, affine or bspline and a supported registration metric.")
    if (
        type(iterations) is not int
        or iterations < 1
        or type(mesh_size) is not int
        or mesh_size < 1
        or not np.isfinite(outside)
    ):
        raise ValueError("Iterations and mesh size must be positive integers and fill finite.")
    for volume, roi in ((fixed, fixed_mask), (moving, moving_mask)):
        if volume.geometry["ndim"] != 3 or min(volume.geometry["shape"]) < 4:
            raise ValueError("Registration requires 3D images with at least four voxels per axis.")
        if np.ptp(volume.array) == 0:
            raise ValueError("Constant images cannot be registered.")
        if roi is not None:
            ImageSample(dict(patient_id="qc", sample_id="grid"), volume, roi)
            if not np.any(roi.array):
                raise ValueError("A supplied registration ROI is empty.")
    fixed_itk, moving_itk = (_to_sitk(x) for x in (fixed, moving))
    fixed_float = sitk.Cast(fixed_itk, sitk.sitkFloat32)
    moving_float = sitk.Cast(moving_itk, sitk.sitkFloat32)
    initial = sitk.CenteredTransformInitializer(
        fixed_float,
        moving_float,
        sitk.AffineTransform(3) if method == "affine" else sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    stages = []

    def run(transform, *, initial_transform=None):
        registration = sitk.ImageRegistrationMethod()
        registration.SetNumberOfThreads(1)
        if metric == "mutual_information":
            registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        elif metric == "correlation":
            registration.SetMetricAsCorrelation()
        else:
            registration.SetMetricAsMeanSquares()
        registration.SetInterpolator(sitk.sitkLinear)
        if initial_transform is None:
            registration.SetOptimizerAsRegularStepGradientDescent(
                learningRate=1.0,
                minStep=1e-4,
                numberOfIterations=iterations,
                gradientMagnitudeTolerance=1e-8,
            )
            registration.SetOptimizerScalesFromPhysicalShift()
        else:
            registration.SetMovingInitialTransform(initial_transform)
            registration.SetOptimizerAsLBFGSB(
                numberOfIterations=iterations, maximumNumberOfFunctionEvaluations=iterations * 8
            )
        registration.SetInitialTransform(transform, inPlace=True)
        levels = [s for s in (4, 2, 1) if min(fixed_itk.GetSize() + moving_itk.GetSize()) // s >= 4]
        registration.SetShrinkFactorsPerLevel(levels)
        registration.SetSmoothingSigmasPerLevel([s / 2 if s > 1 else 0 for s in levels])
        registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        registration.Execute(fixed_float, moving_float)
        stages.append(
            dict(
                iterations=registration.GetOptimizerIteration(),
                metric=float(registration.GetMetricValue()),
                reason=registration.GetOptimizerStopConditionDescription(),
            )
        )
        if (
            not np.isfinite(stages[-1]["metric"])
            or not np.isfinite(transform.GetParameters()).all()
        ):
            raise ValueError("Registration returned non-finite parameters.")
        return transform

    tx = run(initial)
    if method == "bspline":
        spline = sitk.BSplineTransformInitializer(fixed_float, [mesh_size] * 3)
        run(spline, initial_transform=tx)
        tx = sitk.CompositeTransform([tx, spline])
    source_support = mask.from_array(
        np.ones_like(moving.array, dtype=np.uint8), geometry=moving.geometry
    )

    def assess(transform):
        volume = _warp(moving, fixed, transform, outside=outside)
        coverage = _warp(source_support, fixed, transform)
        roi = None if moving_mask is None else _warp(moving_mask, fixed, transform)
        return volume, roi, _quality(fixed, volume, coverage, fixed_mask, roi)

    _, _, before = assess(sitk.Transform(3, sitk.sitkIdentity))
    volume, roi, after = assess(tx)
    if after["overlap_fraction"] == 0 or (roi is not None and not np.any(roi.array)):
        raise ValueError("Registration left no field overlap or removed the entire ROI.")
    qc = dict(
        method=method,
        metric=metric,
        stages=stages,
        before=before,
        after=after,
        outside=float(outside),
        mapping="fixed_to_moving_lps_mm",
    )
    if method == "affine":
        qc["determinant"] = float(np.linalg.det(np.asarray(tx.GetMatrix()).reshape(3, 3)))
        if qc["determinant"] <= 0:
            raise ValueError("Affine registration collapsed or inverted the grid.")
    if method == "bspline":
        field = sitk.TransformToDisplacementFieldFilter()
        field.SetReferenceImage(fixed_float)
        displacement = field.Execute(tx)
        # Convert world-axis vectors to the local orthogonal grid before taking derivatives.
        vectors = sitk.GetArrayFromImage(displacement) @ np.array(
            fixed_float.GetDirection()
        ).reshape(3, 3)
        local = sitk.GetImageFromArray(vectors, isVector=True)
        local.CopyInformation(fixed_float)
        jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(local))
        qc["nonpositive_jacobian_fraction"] = float(np.mean(jac <= 0))
    return Registration(tx, fixed, _grid(moving), volume, roi, qc)
