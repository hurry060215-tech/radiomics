"""Compare paired NIfTI delineations on the same images with native ICC(2,1).

Each input directory has images/ and masks/ with matching NIfTI filenames.
An exact file ID denotes one study case. Verify patient and reader independence
from study records before interpreting the results as inter-reader reliability.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from _common import sha256, write_json

import ov_radiomics as rad
from ov_radiomics.plot_style import COLORS, style_axes

REPRESENTATIVE = {
    "original_firstorder_Mean": "First order · Mean",
    "original_firstorder_Entropy": "First order · Entropy",
    "original_shape_basic_VoxelCount": "Shape · Voxel count",
    "original_glcm_Contrast": "GLCM · Contrast",
    "original_glrlm_ShortRunEmphasis": "GLRLM · Short-run emphasis",
    "original_glszm_SmallAreaEmphasis": "GLSZM · Small-area emphasis",
    "original_gldm_DependenceEntropy": "GLDM · Dependence entropy",
    "original_ngtdm_Coarseness": "NGTDM · Coarseness",
}


def grid_drift(image, mask):
    a, b = image.geometry, mask.geometry
    if a["ndim"] != b["ndim"] or a["shape"] != b["shape"] or a["unit"] != b["unit"]:
        raise ValueError("Image and mask dimensions and spatial units must agree.")
    if a["unit"] != "millimeter":
        raise ValueError("The header-drift protocol requires millimeter units.")
    corners = np.array([(*xyz, 1) for xyz in product(*[(-0.5, n - 0.5) for n in a["shape"]])])
    delta = corners @ (image.affine - mask.affine).T
    return float(np.linalg.norm(delta[:, :3], axis=1).max())


def measure(image, mask, pair, config, label, tolerance):
    drift = grid_drift(image, mask)
    original = mask.array
    metadata = dict(sample_id=pair, patient_id=pair)
    aligned = False
    try:
        sample = rad.ImageSample(metadata, image, mask)
    except ValueError as error:
        if "world-coordinate grids differ" not in str(error) or drift > tolerance:
            raise
        mask = rad.mask.resample_like(mask, image)
        sample = rad.ImageSample(metadata, image, mask)
        aligned = True
    effective = mask.array if aligned else original
    roi = effective == label
    if not roi.any():
        raise ValueError(f"No voxels with selected ROI label {label} in pair {pair}.")
    features = (
        sample.extract(config, roi_label=label, threads=1).features.drop(columns="ID").iloc[0]
    )
    return (
        features,
        roi,
        dict(
            header_drift_mm=drift,
            resampled=aligned,
            changed_alignment_voxels=int((original != effective).sum()),
            source_roi_voxels=int((original == label).sum()),
            effective_roi_voxels=int(roi.sum()),
        ),
    )


def feature_iccs(first, second):
    if not first.index.equals(second.index) or not first.columns.equals(second.columns):
        raise ValueError("Paired case and feature identities must agree.")
    rows = []
    for feature in first.columns:
        values = np.column_stack((first[feature], second[feature]))
        row = dict(
            feature=feature, n_cases=len(values), estimate=np.nan, ci_low=np.nan, ci_high=np.nan
        )
        if not np.isfinite(values).all():
            row["diagnostics"] = "nonfinite_rating_in_complete_pair_matrix"
        else:
            result = rad.icc(values, kind="ICC(2,1)", confidence=0.95)
            low, high = map(float, result["confidence_interval"])
            row.update(
                estimate=float(result["estimate"]),
                ci_low=low,
                ci_high=high,
                diagnostics=";".join(item["code"] for item in result["diagnostics"]),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_iccs(table, path, pairs, different):
    import matplotlib.pyplot as plt

    selected = table.set_index("feature").loc[list(REPRESENTATIVE)]
    fig, ax = plt.subplots(figsize=(10.4, 5.4), constrained_layout=True)
    style_axes(ax)
    ax.grid(False)
    ax.grid(True, axis="x", color=COLORS["grid"], linewidth=0.6)
    finite_bounds = selected[["ci_low", "estimate"]].to_numpy(dtype=float)
    finite_bounds = finite_bounds[np.isfinite(finite_bounds)]
    lower = min(0.0, float(finite_bounds.min())) if finite_bounds.size else 0.0
    for i, row in enumerate(selected.itertuples()):
        valid_ci = np.isfinite([row.ci_low, row.ci_high]).all()
        if valid_ci:
            ax.hlines(i, row.ci_low, row.ci_high, color=COLORS["primary"], linewidth=2)
            ax.plot([row.ci_low, row.ci_high], [i, i], "|", color=COLORS["primary"])
        if np.isfinite(row.estimate):
            ax.plot(row.estimate, i, "o", color=COLORS["primary"])
        point = f"{row.estimate:.3f}" if np.isfinite(row.estimate) else "Undefined"
        interval = f"[{row.ci_low:.3f}, {row.ci_high:.3f}]" if valid_ci else "CI undefined"
        ax.text(
            1.03,
            i,
            f"{point}   {interval}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=COLORS["ink"],
        )
    ax.set(
        yticks=range(len(selected)),
        yticklabels=list(REPRESENTATIVE.values()),
        ylim=(len(selected) - 0.4, -0.6),
        xlim=(lower - 0.04, 1.04),
        xlabel="Absolute agreement · ICC(2,1)",
    )
    title = "Repeated-input control" if different == 0 else "Repeated ROI measurements"
    ax.set_title(
        f"{title} · {pairs} paired cases",
        loc="left",
        color=COLORS["ink"],
        fontweight="semibold",
        pad=27,
    )
    subtitle = f"Selected ROIs differ in {different}/{pairs} cases. " + (
        "Identical inputs cannot estimate inter-reader variability."
        if different == 0
        else "Points show estimates and bars show available 95% confidence intervals."
    )
    ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=9, color=COLORS["neutral"])
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", type=int, default=1)
    parser.add_argument("--bins", type=int, default=32)
    parser.add_argument(
        "--header-drift-mm",
        type=float,
        default=0,
        help="Permit explicit nearest-neighbor mask alignment up to this world-corner drift",
    )
    args = parser.parse_args()
    if args.output.exists() or args.label <= 0 or args.bins < 2:
        parser.error("Use a new output directory, a positive ROI label, and at least two bins.")
    if not np.isfinite(args.header_drift_mm) or args.header_drift_mm < 0:
        parser.error("The header drift limit must be nonnegative and finite.")
    first, second = [
        rad.match_images(p).set_index("ID").sort_index() for p in (args.first, args.second)
    ]
    if not first.index.equals(second.index) or len(first) < 2:
        raise ValueError(
            "The two delineation sets require identical paired case IDs and at least two cases."
        )
    config = dict(
        profile="python_golden_v1",
        discretization=dict(method="fixed_count", count=args.bins),
        aggregation="direction_mean",
        gldm_alpha=0,
        voxel_array_shift=0.0,
    )
    sides = [[], []]
    audit = []
    for i, case in enumerate(first.index):
        pair = f"case-{i + 1:04}"
        files = [first.loc[case], second.loc[case]]
        images = [rad.image.read_nifti(f.image) for f in files]
        if grid_drift(*images) != 0 or not np.array_equal(
            images[0].array, images[1].array, equal_nan=True
        ):
            raise ValueError(
                f"Repeat delineations must use identical image voxels and world grid ({pair})."
            )
        record = dict(pair=pair, identical_image_voxels=True)
        for key in ("image", "mask"):
            record[f"identical_{key}_files"] = sha256(files[0][key]) == sha256(files[1][key])
        masks = [rad.mask.read_nifti(f["mask"]) for f in files]
        source_same_grid = grid_drift(*masks) == 0
        record["identical_source_masks"] = source_same_grid and np.array_equal(
            masks[0].array, masks[1].array
        )
        rois = []
        for side, (image, mask) in enumerate(zip(images, masks)):
            features, roi, qa = measure(image, mask, pair, config, args.label, args.header_drift_mm)
            sides[side].append(features.rename(pair))
            rois.append(roi)
            record.update({f"set{side + 1}_{k}": v for k, v in qa.items()})
        record["roi_changed_voxels"] = int((rois[0] != rois[1]).sum())
        record["roi_dice"] = (
            2 * int((rois[0] & rois[1]).sum()) / (int(rois[0].sum()) + int(rois[1].sum()))
        )
        audit.append(record)
    frames = [pd.DataFrame(side) for side in sides]
    table = feature_iccs(*frames)
    different = sum(row["roi_changed_voxels"] > 0 for row in audit)
    args.output.mkdir(parents=True, exist_ok=False)
    for i, frame in enumerate(frames):
        frame.to_csv(args.output / f"features-set{i + 1}.csv", index_label="pair")
    pd.DataFrame(audit).to_csv(args.output / "pair-qc.csv", index=False)
    table.to_csv(args.output / "icc-features.csv", index=False)
    plot_iccs(table, args.output / "icc-representative.png", len(first), different)
    write_json(
        args.output / "summary.json",
        dict(
            n_pairs=len(first),
            identical_image_files=sum(row["identical_image_files"] for row in audit),
            identical_mask_files=sum(row["identical_mask_files"] for row in audit),
            different_effective_rois=different,
            identical_feature_tables=frames[0].equals(frames[1]),
            features=len(table),
            finite_estimates=int(table.estimate.notna().sum()),
            finite_intervals=int(table.ci_low.notna().sum()),
            interpretation="identical selected inputs; repeatability control only"
            if different == 0
            else "paired delineations; reader independence requires separate documentation",
            icc="ICC(2,1)",
            confidence=0.95,
            config=config,
            selected_label=args.label,
            max_allowed_header_drift_mm=args.header_drift_mm,
            representative_features=list(REPRESENTATIVE),
            backend=rad.backend_info(),
        ),
    )


if __name__ == "__main__":
    main()
