"""Repeat the untimed-setup, prepared-PAT1 family diagnostic, one worker per invocation."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--repetition", type=int, choices=range(1, 8), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[name] = "1"
    import numpy as np
    from profile_native_boundary import check_features, load_inputs

    import ov_radiomics as rad

    values, labels, spec, reference = load_inputs(args.fixtures, ROOT)
    image = rad.image.from_array(
        values, affine=spec["dataset"]["prepared_affine_ras_mm"], spatial_unit="mm"
    )
    sample = rad.ImageSample(
        {"sample_id": "PAT1", "patient_id": "PAT1"},
        image,
        rad.mask.from_array(labels, geometry=image.geometry),
    )
    families = ["firstorder", "shape_basic", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]
    modes = {
        "all": families,
        "without_glrlm": [f for f in families if f != "glrlm"],
        "glrlm_only": ["glrlm"],
        "without_glcm": [f for f in families if f != "glcm"],
        "without_glszm": [f for f in families if f != "glszm"],
        "without_ngtdm_and_gldm": [f for f in families if f not in ("ngtdm", "gldm")],
    }
    order = list(modes)
    index = args.repetition - 1
    shift = index % len(order)
    order = order[shift:] + order[:shift]
    if index % 2:
        order.reverse()
    results, timings = {}, {}
    for measured in (False, True):
        for mode in order:
            start = time.perf_counter_ns()
            frame = sample.extract(
                spec["native_extraction"], families=modes[mode], threads=1
            ).features
            elapsed = time.perf_counter_ns() - start
            if measured:
                timings[mode] = elapsed / 1e6
                results[mode] = frame.drop(columns="ID").iloc[0].to_dict()
    full = results["all"]
    check_features(full, reference)
    for subset in results.values():
        for name, value in subset.items():
            if np.float64(full[name]).tobytes() != np.float64(value).tobytes():
                raise ValueError(f"Family subset changed {name}")
    ordered = np.array([full[k] for k in reference["output_feature_order"]], dtype="<f8")
    observation = {
        "repetition": args.repetition,
        "order": order,
        "milliseconds": timings,
        "feature_sha256": hashlib.sha256(ordered.tobytes()).hexdigest(),
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(observation, handle, indent=2)


if __name__ == "__main__":
    main()
