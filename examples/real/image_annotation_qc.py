"""Audit paired JPEG/LabelMe annotations and render observed labels for three tasks."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _common import output_directory, write_json
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from PIL import Image

from ov_radiomics.plot_style import CATEGORICAL, COLORS, style_axes

TITLES = {
    "classification": "Image-level classification",
    "detection": "Object detection",
    "segmentation": "Region segmentation",
}


def read_annotation(task, image_path, annotation_path):
    data = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    if Path(data["imagePath"].replace("\\", "/")).name != image_path.name:
        raise ValueError("Declared imagePath differs from the paired JPEG filename.")
    with Image.open(image_path) as image:
        if image.format != "JPEG":
            raise ValueError("Expected a JPEG image.")
        image.load()
        size = image.size
    if size != (data["imageWidth"], data["imageHeight"]):
        raise ValueError("Annotated width/height differ from decoded JPEG dimensions.")
    flags = data["flags"]
    if not isinstance(flags, dict) or not all(type(x) is bool for x in flags.values()):
        raise ValueError("Image flags must be a dictionary of booleans.")
    active = [name for name, value in flags.items() if value]
    shapes = []
    if not isinstance(data["shapes"], list):
        raise ValueError("Expected a list of shapes.")
    for shape in data["shapes"]:
        label, kind = shape["label"], shape["shape_type"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("An annotation is missing its class label.")
        expected = {"detection": "rectangle", "segmentation": "polygon"}.get(task)
        if kind != expected:
            raise ValueError(f"Unexpected shape type {kind!r} for {task}.")
        points = np.asarray(shape["points"], dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Shape coordinates must be finite x/y pairs.")
        if (points < 0).any() or (points > size).any():
            raise ValueError("Shape coordinates exceed the image edge.")
        if kind == "rectangle":
            if len(points) != 2 or (np.ptp(points, axis=0) == 0).any():
                raise ValueError(
                    "A rectangle requires two distinct opposite corners and nonzero area."
                )
            (x0, y0), (x1, y1) = points
            points = np.asarray([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        else:
            x, y = points.T
            area = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
            if len(np.unique(points, axis=0)) < 3 or area == 0:
                raise ValueError("A polygon requires three distinct vertices and nonzero area.")
        shapes.append((label, points))
    if task == "classification" and len(active) != 1:
        raise ValueError("Single-label classification requires exactly one true image flag.")
    return size, active, shapes


def render(task, image_path, active, shapes, labels, destination):
    colors = {name: CATEGORICAL[i % len(CATEGORICAL)] for i, name in enumerate(sorted(labels))}
    with Image.open(image_path) as source:
        pixels = np.asarray(source.convert("RGB"))
    h, w = pixels.shape[:2]
    fig, (original, annotation) = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    for ax, title in [(original, "Source image"), (annotation, "Source annotation")]:
        style_axes(ax)
        ax.imshow(pixels, extent=(0, w, h, 0), interpolation="nearest")
        ax.set(xlim=(0, w), ylim=(h, 0), xlabel="x (pixels)", ylabel="y (pixels)")
        ax.grid(False)
        ax.set_title(title, loc="left", color=COLORS["ink"], weight="bold")
    if task == "classification":
        annotation.text(
            0.03,
            0.96,
            "Image label: " + active[0],
            transform=annotation.transAxes,
            va="top",
            color="white",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=colors[active[0]], edgecolor="white"),
        )
    for label, points in shapes:
        outline = Polygon(points, closed=True, fill=False, edgecolor=colors[label], linewidth=1.9)
        outline.set_path_effects([patheffects.withStroke(linewidth=3.5, foreground="white")])
        annotation.add_patch(outline)
    present = sorted({label for label, _ in shapes})
    if present:
        handles = [Line2D([], [], color=colors[label], label=label, lw=2.4) for label in present]
        annotation.legend(handles=handles, loc="upper right", title="Annotated class")
    fig.suptitle(TITLES[task], color=COLORS["ink"], weight="bold")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def audit(inputs, output):
    dest = output_directory(output)
    records, summary = [], {}
    for task, root in inputs.items():
        if not root.is_dir():
            raise FileNotFoundError(root)
        images = {}
        for path in root.iterdir():
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
                if path.stem in images:
                    raise ValueError("Ambiguous JPEG basename in input directory.")
                images[path.stem] = path
        annotations = {path.stem: path for path in root.glob("*.json")}
        if not images and not annotations:
            raise ValueError(f"No JPEG or JSON input in {root}.")
        class_counts, shape_counts = Counter(), Counter()
        preview = None
        valid = 0
        for key in sorted(images.keys() | annotations.keys()):
            row = dict(
                task=task, record=key, status="failed", width="", height="", objects="", error=""
            )
            try:
                if key not in images or key not in annotations:
                    raise ValueError("Missing JPEG or JSON counterpart.")
                size, active, shapes = read_annotation(task, images[key], annotations[key])
                valid += 1
                class_counts.update(active)
                shape_counts.update(name for name, _ in shapes)
                row.update(status="passed", width=size[0], height=size[1], objects=len(shapes))
                if preview is None or len(shapes) > len(preview[2]):
                    preview = (images[key], active, shapes)
            except (ValueError, OSError, TypeError, KeyError) as exc:
                row["error"] = str(exc)
            records.append(row)
        if preview is not None:
            render(task, *preview, set(class_counts) | set(shape_counts), dest / f"{task}.png")
        summary[task] = dict(
            jpeg_files=len(images),
            json_files=len(annotations),
            valid_records=valid,
            failed_records=len(images.keys() | annotations.keys()) - valid,
            active_image_flags=dict(class_counts),
            shapes_by_label=dict(shape_counts),
            preview_record=None if preview is None else preview[0].stem,
        )
    with (dest / "records.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(dest / "summary.json", summary)
    return 2 if any(g["failed_records"] for g in summary.values()) else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in TITLES:
        parser.add_argument(
            "--" + name, type=Path, required=True, help="Paired JPEG/JSON directory"
        )
    parser.add_argument("--output", type=Path, required=True, help="New local results directory")
    args = parser.parse_args()
    raise SystemExit(audit({name: getattr(args, name) for name in TITLES}, args.output))
