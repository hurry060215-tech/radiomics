"""Opt-in, full-field transforms on canonical z,y,x scalar volumes."""

from importlib import import_module
from itertools import product
from numbers import Integral, Real

import numpy as np

from ._backend import resolve_backend

_STANDARD = ("wavelet", "log")
_POINTWISE = ("square", "squareroot", "logarithm", "exponential")
_INTENSITY = _POINTWISE + ("gradient",)
_PATTERNS = ("lbp2d", "lbp3d")
PROFILES = {
    "original": (),
    "standard": _STANDARD,
    "pointwise": _POINTWISE,
    "transforms": _INTENSITY,
    "lbp": _PATTERNS,
    "all": _STANDARD + _INTENSITY + _PATTERNS,
    **{name: (name,) for name in _STANDARD + _INTENSITY + _PATTERNS},
}


def _optional(name):
    try:
        return import_module(name)
    except ImportError as exc:
        raise ImportError(f"{name} is required. Install ov-radiomics[filters].") from exc


def _wavelet_channels(wavelet, levels):
    if isinstance(levels, bool) or not isinstance(levels, Integral) or levels < 1:
        raise ValueError("levels must be a positive integer.")
    if not isinstance(wavelet, str) or not wavelet.strip():
        raise ValueError("Specify a discrete wavelet name, e.g. coif1.")
    family = _optional("pywt").Wavelet(wavelet).name
    for level in range(1, levels + 1):
        prefix = "wavelet" if level == 1 else f"wavelet{level}"
        for letters in product("LH", repeat=3):
            band = "".join(letters)
            if band != "LLL":
                yield (
                    f"{prefix}-{band}",
                    dict(kind="wavelet", wavelet=family, level=level, band=band),
                )
    yield f"{prefix}-LLL", dict(kind="wavelet", wavelet=family, level=int(levels), band="LLL")


def channel_plan(profile, sigmas, wavelet, levels):
    """One ordered extraction plan. Never silently drop an uncomputable channel."""
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError(f"Unknown filter profile {profile!r}, choose from {tuple(PROFILES)}.")
    selected = PROFILES[profile]
    channels = {}
    if "wavelet" in selected:
        channels.update(_wavelet_channels(wavelet, levels))
    if "log" in selected:
        sigmas = (sigmas,) if isinstance(sigmas, Real) else tuple(sigmas)
        if not sigmas or any(
            isinstance(s, bool) or not isinstance(s, Real) or not np.isfinite(s) or s <= 0
            for s in sigmas
        ):
            raise ValueError("LoG sigmas must be finite, positive millimeter values.")
        if len(set(map(float, sigmas))) != len(sigmas):
            raise ValueError("LoG sigmas must be distinct.")
        for sigma in sigmas:
            channel = "log-sigma-" + str(float(sigma)).replace(".", "-") + "-mm-3D"
            channels[channel] = dict(kind="log", sigma_mm=float(sigma), normalized=True)
    for kind in _INTENSITY:
        if kind in selected:
            channels[kind] = dict(kind=kind)
    if "lbp2d" in selected:
        channels["lbp-2D"] = dict(
            kind="lbp2d", axis="z", radius_voxels=1, samples=8, method="uniform"
        )
    if "lbp3d" in selected:
        for component in ("m1", "m2", "k"):
            channels[f"lbp-3D-{component}"] = dict(
                kind="lbp3d", component=component, radius_voxels=1, subdivisions=1
            )
    return channels


def filter_versions(channels):
    """Identify the optional implementations actually used for these channels."""
    kinds = {params["kind"] for params in channels.values()}
    versions = {"numpy": np.__version__}
    if "wavelet" in kinds:
        versions["PyWavelets"] = _optional("pywt").__version__
    if "log" in kinds:
        versions["SimpleITK"] = _optional("SimpleITK").Version_VersionString()
    if "lbp2d" in kinds:
        versions["scikit-image"] = _optional("skimage").__version__
    if "lbp3d" in kinds:
        versions["scipy"] = _optional("scipy").__version__
        versions["trimesh"] = _optional("trimesh").__version__
    return versions


def _wavelet_images(values, channels):
    import pywt

    crop = tuple(slice(0, size) for size in values.shape)
    padding = [(0, size % 2) for size in values.shape]
    low = np.pad(values, padding, mode="wrap") if any(v[1] for v in padding) else values
    current_level = 0
    for params in channels.values():
        if params["kind"] != "wavelet":
            continue
        if current_level != params["level"]:
            # A separate undecimated 1-level transform acts on the preceding low pass.
            # Keys run from the x axis to z, opposite to our array order.
            bands = pywt.swtn(low, params["wavelet"], level=1, axes=(2, 1, 0))[0]
            low = bands.pop("aaa")
            current_level = params["level"]
        key = params["band"].replace("L", "a").replace("H", "d")
        yield (low if key == "aaa" else bands.pop(key))[crop]


def _log_image(values, spacing, sigma):
    import SimpleITK as sitk

    required = np.maximum(4, np.ceil(sigma / spacing) + 1)
    if np.any(np.asarray(values.shape[::-1]) < required):
        raise ValueError(
            f"LoG sigma {sigma} mm requires xyz size >= {required.tolist()} "
            f"at spacing {spacing.tolist()} mm, got {values.shape[::-1]}."
        )
    operation = sitk.LaplacianRecursiveGaussianImageFilter()
    operation.SetSigma(sigma)
    operation.SetNormalizeAcrossScale(True)
    operation.SetNumberOfWorkUnits(1)
    volume = sitk.GetImageFromArray(values)
    volume.SetSpacing(spacing.tolist())
    return sitk.GetArrayFromImage(operation.Execute(volume))


def _lbp2d(values):
    from skimage.feature import local_binary_pattern

    output = np.empty_like(values)
    for index, plane in enumerate(values):
        # Some scikit-image builds request a writable Cython memory view.
        output[index] = local_binary_pattern(plane.copy(), P=8, R=1, method="uniform")
    return output


def _harmonics(vertices):
    from scipy import special

    # Match the historical polar/azimuth argument convention. The newer scipy
    # function reverses the order both of degree/order and of the angular axes.
    polar = np.arccos(np.clip(vertices[:, 2], -1, 1))
    azimuth = np.arctan2(vertices[:, 1], vertices[:, 0])

    def harmonic(n, m):
        if hasattr(special, "sph_harm_y"):
            return special.sph_harm_y(n, m, np.abs(azimuth), polar)
        return special.sph_harm(m, n, polar, azimuth)

    return np.column_stack([harmonic(1, m) for m in (-1, 0, 1)])


def _lbp3d(values, selected):
    from scipy.ndimage import map_coordinates, spline_filter
    from scipy.stats import kurtosis
    from trimesh.creation import icosphere

    vertices = np.asarray(icosphere(subdivisions=1, radius=1).vertices)
    basis = _harmonics(vertices)
    # Y00 is constant. Equal neighbor counts must give exactly equal values:
    # position-dependent rounding can otherwise move one voxel across a
    # percentile cutoff when computing robust mean absolute deviation.
    scale = np.sqrt(len(vertices)) / (4 * np.pi)
    points = np.argwhere(selected)
    components = np.empty((3, len(points)), dtype=float)
    # Apply the spline prefilter once, then bound the per-voxel interpolation
    # and harmonic workspaces independently of the number of voxels in the ROI.
    coefficients = spline_filter(values, order=3)
    for start in range(0, len(points), 4096):
        span = slice(start, start + 4096)
        centers = points[span]
        offsets = centers[:, None, :] + vertices
        samples = map_coordinates(
            coefficients, offsets.transpose(2, 0, 1), order=3, prefilter=False
        )
        components[2, span] = kurtosis(samples, axis=1)
        binary = samples >= values[tuple(centers.T)][:, None]
        components[0, span] = binary.sum(axis=1) * scale
        projected = (binary[..., None] * basis).sum(axis=1)
        responses = (projected[:, None, :] * basis).sum(axis=2)
        # Preserve vertex order as in the strided two-channel reference.
        # Pairwise summation can split ties at a trimmed percentile boundary.
        squared = np.square(responses)
        np.add.accumulate(squared, axis=1, out=squared)
        components[1, span] = np.sqrt(squared[:, -1]).real
    if not np.isfinite(components).all():
        raise ValueError("LBP3D has undefined spherical moments in the selected ROI.")
    for component in components:
        output = np.zeros_like(values)
        output[selected] = component
        yield output


def filtered_images(values, selected, spacing, channels):
    """Evaluate filters before any bounding-box crop, one output at a time."""
    wavelets = _wavelet_images(values, channels)
    patterns = _lbp3d(values, selected)
    for name, params in channels.items():
        kind = params["kind"]
        if kind == "wavelet":
            volume = next(wavelets)
        elif kind == "log":
            volume = _log_image(values, spacing, params["sigma_mm"])
        elif kind == "lbp2d":
            volume = _lbp2d(values)
        elif kind == "lbp3d":
            volume = next(patterns)
        else:
            volume = resolve_backend("rust").intensity_transform(values, kind, spacing.tolist())
        if not np.isfinite(volume).all():
            raise ValueError(f"Non-finite output from {name}.")
        yield name, volume
