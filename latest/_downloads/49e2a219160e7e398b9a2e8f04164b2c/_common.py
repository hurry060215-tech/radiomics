"""Small input/output and display utilities; calculations stay in public Rust APIs."""

import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np


def grid_drift(image, mask):
    a, b = image.geometry, mask.geometry
    if a["ndim"] != b["ndim"] or a["shape"] != b["shape"] or a["unit"] != b["unit"]:
        raise ValueError("Image and mask dimensions and spatial units must agree.")
    if a["unit"] != "millimeter":
        raise ValueError("The header-drift protocol requires millimeter units.")
    corners = np.array([(*xyz, 1) for xyz in product(*[(-0.5, n - 0.5) for n in a["shape"]])])
    delta = corners @ (image.affine - mask.affine).T
    return float(np.linalg.norm(delta[:, :3], axis=1).max())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    def encode(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(type(item).__name__)

    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2, default=encode)
        handle.write("\n")


def output_directory(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def read_rows(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(required) <= set(reader.fieldnames or []):
            raise ValueError(
                "Missing required CSV columns: "
                + ", ".join(sorted(set(required) - set(reader.fieldnames or [])))
            )
        rows = list(reader)
    if not rows:
        raise ValueError("Input manifest is empty.")
    for row in rows:
        if any(row.get(key) is None or not row[key].strip() for key in required):
            raise ValueError("Required IDs/paths must be nonempty strings.")
        for key, value in list(row.items()):
            if value is None:
                row[key] = ""
    return rows


def save_feature_table(table, path):
    table.save(path)
    table.metadata.to_csv(Path(path).with_name(Path(path).stem + "-metadata.csv"), index=False)


def plot_overlay(directory, path, label, coordinate_label):
    """Render only a bounded, already native-rasterized display canvas."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    from ov_radiomics.plot_style import SEQUENTIAL, style_axes

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    canvas = manifest["canvas"]
    if canvas["width"] * canvas["height"] > 4_000_000:
        raise ValueError("Preview canvas exceeds4million pixels; increase --overlay-pixel-size.")
    values = np.full((canvas["height"], canvas["width"]), np.nan)
    coverage = np.zeros(values.shape, dtype=np.uint64)
    for block in manifest["blocks"]:
        with np.load(directory / block["path"]) as data:
            y, x, h, w = block["y"], block["x"], block["height"], block["width"]
            values[y : y + h, x : x + w] = data["values"]
            coverage[y : y + h, x : x + w] = data["coverage"]
    x0, y0 = canvas["origin0"]
    sx, sy = canvas["pixel_size0"]
    extent = (x0, x0 + canvas["width"] * sx, y0 + canvas["height"] * sy, y0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    cmap = SEQUENTIAL.copy()
    cmap.set_bad((0, 0, 0, 0))
    image = axes[0].imshow(
        np.ma.masked_invalid(values),
        origin="upper",
        extent=extent,
        cmap=cmap,
        interpolation="nearest",
    )
    fig.colorbar(image, ax=axes[0], label=label)
    image = axes[1].imshow(
        np.ma.masked_where(coverage == 0, coverage),
        origin="upper",
        extent=extent,
        cmap=cmap,
        interpolation="nearest",
        vmin=0,
        vmax=max(1, int(coverage.max())),
    )
    bar = fig.colorbar(image, ax=axes[1], label="Valid tile coverage count")
    bar.locator = MaxNLocator(integer=True)
    bar.update_ticks()
    axes[0].set_title("Measured tile feature · overlap mean")
    axes[1].set_title("Coverage of valid tile pixels")
    for axis in axes:
        axis.set(xlabel=coordinate_label + " x", ylabel=coordinate_label + " y")
        style_axes(axis)
        axis.grid(False)
    fig.savefig(path, dpi=180, transparent=True)
    plt.close(fig)


def plot_patch_qc(patch, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    from ov_radiomics.plot_style import COLORS, style_axes

    image = patch.image.array
    mask = np.asarray(patch.qc["tissue_mask"], dtype=bool).reshape(image.shape[:2])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].imshow(image)
    axes[0].set_title("Decoded patch")
    axes[1].imshow(image)
    axes[1].imshow(
        np.ma.masked_where(~mask, mask),
        cmap=ListedColormap([COLORS["secondary"]]),
        interpolation="nearest",
        alpha=0.40,
    )
    scores = patch.qc["scores"]
    axes[1].set_title("QC tissue mask · " + format(scores["tissue_fraction"], ".1%") + " of patch")
    for axis in axes:
        axis.set(xlabel="Decoded patch x (pixels)", ylabel="Decoded patch y (pixels)")
        style_axes(axis)
        axis.grid(False)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
