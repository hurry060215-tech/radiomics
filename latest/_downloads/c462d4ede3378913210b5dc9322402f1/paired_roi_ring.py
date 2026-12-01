"""Extract paired intralesional and physical-distance ring features from a NIfTI cohort."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from _common import grid_drift, output_directory, sha256, write_json

import ov_radiomics as rad


def align_mask(image, mask, metadata, tolerance):
    drift = grid_drift(image, mask)
    try:
        rad.ImageSample(metadata, image, mask)
    except ValueError as error:
        if "world-coordinate grids differ" not in str(error) or drift > tolerance:
            raise
        mask = rad.mask.resample_like(mask, image)
        rad.ImageSample(metadata, image, mask)
        return mask, drift, True
    return mask, drift, False


def preview(path, image, tumor, ring):
    import matplotlib.pyplot as plt

    from ov_radiomics.plot_style import COLORS

    pixels = image.array
    if pixels.ndim == 3:
        z = int(tumor.sum(axis=(1, 2)).argmax())
        pixels, tumor, ring = pixels[z], tumor[z], ring[z]
        title = f"Source axial index {z}"
    else:
        title = "Source image"
    lo, hi = np.percentile(pixels[np.isfinite(pixels)], [1, 99])
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4), constrained_layout=True)
    for ax, label in zip(axes, [title, "ROI and measured ring"]):
        ax.imshow(pixels, cmap="gray", origin="lower", vmin=lo, vmax=hi)
        ax.set(title=label, xlabel="Source voxel x", ylabel="Source voxel y")
    # Show only the selected labels. The full 3D masks are used for extraction.
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch

    overlay = np.zeros((*pixels.shape, 4))
    overlay[tumor] = to_rgba(COLORS["secondary"], 0.55)
    overlay[ring] = to_rgba(COLORS["primary"], 0.65)
    axes[1].imshow(overlay, origin="lower", interpolation="nearest")
    axes[1].legend(
        handles=[
            Patch(color=COLORS["secondary"], label="ROI"),
            Patch(color=COLORS["primary"], label="Ring"),
        ],
        loc="lower left",
        fontsize="small",
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def extract_pair(row, args, config, qa, preview_path):
    image = rad.image.read_nifti(row["image"])
    mask = rad.mask.read_nifti(row["mask"])
    metadata = {"sample_id": row["ID"], "patient_id": row["patient_id"]}
    for field in ("lesion_id", "modality", "timepoint", "center", "slide_id"):
        if field in row and pd.notna(row[field]):
            metadata[field] = row[field]
    qa.update(image_sha256=sha256(row["image"]), mask_sha256=sha256(row["mask"]))
    aligned, qa["mask_corner_drift_mm"], qa["mask_resampled"] = align_mask(
        image, mask, metadata, args.max_header_drift_mm
    )
    label = int(row["roi_label"]) if pd.notna(row["roi_label"]) else args.roi_label
    qa["roi_label"] = label
    roi = rad.mask.select_labels(aligned, [label])
    organ = None
    if pd.notna(row["organ_mask"]):
        organ = rad.mask.read_nifti(row["organ_mask"])
        qa["organ_sha256"] = sha256(row["organ_mask"])
        organ, qa["organ_corner_drift_mm"], qa["organ_resampled"] = align_mask(
            image, organ, metadata, args.max_header_drift_mm
        )
    ring = rad.mask.peritumoral_ring(
        roi, inner_mm=args.inner_mm, outer_mm=args.outer_mm, organ_mask=organ
    )
    roi_array, ring_array = roi.array.astype(bool), ring.array.astype(bool)
    qa.update(roi_voxels=int(roi_array.sum()), ring_voxels=int(ring_array.sum()))
    if not qa["ring_voxels"]:
        raise ValueError("Empty ring after applying the radii, field of view and organ mask.")
    if np.any(roi_array & ring_array):
        raise RuntimeError("The native external ring overlaps the selected ROI.")
    qa["ring_touches_image_edge"] = any(
        np.take(ring_array, [0, -1], axis=axis).any() for axis in range(ring_array.ndim)
    )
    tables = {}
    for region, selected in (("roi", roi), ("ring", ring)):
        sample = rad.ImageSample(dict(metadata, region=region), image, selected)
        tables[region] = sample.extract(
            config, families=None if args.full else ["firstorder", "shape_basic"]
        )
        qa[f"{region}_undefined_features"] = int(
            tables[region].features.drop(columns="ID").isna().sum().sum()
        )
    pair = rad.research.concat(
        tables,
        key_fields=["sample_id", "patient_id"],
        varying_fields=["region"],
        already_registered=True,
    )
    if preview_path is not None:
        preview(preview_path, image, roi_array, ring_array)
    if pd.notna(row.get("region")):
        metadata["input_region"] = row["region"]
    return {**metadata, **pair.features.drop(columns="ID").iloc[0].to_dict()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--inner-mm", type=float, default=0)
    parser.add_argument("--outer-mm", type=float, required=True)
    parser.add_argument("--bin-count", type=int, required=True)
    parser.add_argument(
        "--roi-label", type=int, default=1, help="Per-row roi_label overrides this."
    )
    parser.add_argument(
        "--max-header-drift-mm",
        type=float,
        default=0,
        help="Explicit upper bound for nearest-neighbor correction on like grids.",
    )
    parser.add_argument("--full", action="store_true", help="Include the native texture families.")
    parser.add_argument("--preview", action="store_true", help="Save a local first-pair PNG.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not np.isfinite([args.inner_mm, args.outer_mm, args.max_header_drift_mm]).all():
        parser.error("Radii and header tolerance must be finite.")
    if not 0 <= args.inner_mm < args.outer_mm or args.max_header_drift_mm < 0:
        parser.error("Require 0 <= inner-mm < outer-mm and a nonnegative header tolerance.")
    if args.bin_count < 1 or not 0 < args.roi_label <= np.iinfo(np.uint32).max:
        parser.error("bin-count must be positive and roi-label must be a positive uint32.")
    cohort = rad.read_cohort(args.cohort)
    output = output_directory(args.output)
    config = dict(
        profile="python_golden_v1",
        discretization=dict(method="fixed_count", count=args.bin_count),
        aggregation="direction_mean",
        gldm_alpha=0,
        voxel_array_shift=0,
    )
    measurements, qc = [], []
    for row in cohort.to_dict("records"):
        qa = dict(sample_id=row["ID"], patient_id=row["patient_id"], status="failed")
        try:
            path = output / "region-preview.png" if args.preview and not measurements else None
            measurements.append(extract_pair(row, args, config, qa, path))
            qa["status"] = "ok"
        except (ValueError, OSError, RuntimeError) as error:
            qa["error"] = str(error)
        qc.append(qa)
    pd.DataFrame(qc).to_csv(output / "pair-qc.csv", index=False)
    if measurements:
        pd.DataFrame(measurements).to_csv(output / "paired-features.csv", index=False)
    write_json(
        output / "summary.json",
        dict(
            samples=len(cohort),
            complete_pairs=len(measurements),
            failed=len(qc) - len(measurements),
            cohort_sha256=sha256(args.cohort),
            backend=rad.backend_info(),
            config=config,
            inner_mm=args.inner_mm,
            outer_mm=args.outer_mm,
            max_header_drift_mm=args.max_header_drift_mm,
            default_roi_label=args.roi_label,
            full_features=args.full,
            ring_definition="Voxel-center Euclidean distances in mm, inner < distance <= outer; "
            "within the image field of view and optional nonzero organ mask.",
        ),
    )
    print(f"{len(measurements)} complete pairs out of {len(cohort)}. Results: {output}")
    return 0 if len(measurements) == len(cohort) else 1


if __name__ == "__main__":
    raise SystemExit(main())
