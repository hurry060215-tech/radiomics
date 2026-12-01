"""Compare two wheels and frozen PyRadiomics on the two declared PAT1 cases."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import benchmark_radiomics as benchmark
import profile_parallel_extraction as parallel
from profile_native_boundary import check_features, host_info, load_inputs, sha, write_json
from profile_native_memory import own_memory

ROOT = Path(__file__).resolve().parents[1]
THREAD_ENV = dict.fromkeys(
    (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ),
    "1",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def worker(job):
    import numpy as np

    plan = read_json(ROOT / "benchmarks/v2/radiomics-plan.json")
    path = Path(job["output"])
    if job["engine"] == "reference-probe":
        result = benchmark.worker(
            dict(
                backend="python",
                plan_contents=plan,
                describe_only=True,
                expected_reference=benchmark.frozen_reference_provenance(plan),
            )
        )
        write_json(path, result["environment"])
        return
    fixture = Path(job["fixture"])
    stage = job["stage"]
    reference = read_json(fixture / "bbox_crop_reference.json")
    if job["engine"] == "reference":
        manifest = read_json(fixture.parent / "manifest.json")
        ct_plan = read_json(ROOT / "benchmarks/v2/radiomics-ct-plan.json")
        dataset = next(row for row in manifest["datasets"] if row["id"] == ct_plan["dataset"]["id"])
        case = next(
            c
            for c in benchmark.cases(plan, manifest, ct_plan)
            if c["level"] == stage and c["dataset"] == dataset["id"]
        )
        preflight = read_json(job["reference_environment"])
        result = benchmark.worker(
            dict(
                backend="python",
                case=case,
                dataset_contents=dataset,
                fixtures=str(fixture.parent),
                observation_directory=str(path),
                plan_contents=plan,
                warmup_calls=1,
                expected_package_path=preflight["package_path"],
                preflight_environment=preflight,
                environment_snapshot_sha256=sha(job["reference_environment"]),
            )
        )
        if result["status"] != "ok":
            raise RuntimeError(result["error"])
        write_json(path / "worker.json", result)
        for values in (result["warmup"][0]["comparison_values"], result["comparison_values"]):
            if values["sample_ids"] != ["public_ct_pat1-R0000"]:
                raise ValueError("PAT1 source row identity changed.")
            features = dict(zip(values["feature_names"], values["values"][0]))
            check_features(features, reference)
        elapsed = result["elapsed_seconds"] * 1000
        rss = result["peak_memory_bytes"]
    else:
        parallel.worker(
            SimpleNamespace(
                output=path,
                fixtures=fixture,
                stage=stage,
                kind="runtime",
                threads=job["threads"],
                warmups=1,
                repeats=1,
            ),
            retain_features=True,
        )
        result = read_json(path / "worker.json")
        if Path(result["package"]).resolve().parent != Path(job["package"]) / "ov_radiomics":
            raise RuntimeError("The native worker imported a package outside the measured wheel.")
        features = result["final_feature_values"]
        elapsed = result["raw_nanoseconds"][0] / 1e6
        rss = result["lifetime_peak_rss_bytes"]
    vector = np.array([features[k] for k in reference["output_feature_order"]], dtype="<f8")
    peak = max(rss, own_memory("after_result_transport")["lifetime_peak_rss_bytes"])
    if peak > plan["execution"]["memory_budget_bytes"]:
        raise RuntimeError("PAT1 worker exceeded the frozen process memory budget.")
    write_json(
        path / "measure.json",
        dict(
            elapsed_ms=elapsed,
            peak_rss_bytes=peak,
            ordered_f64_sha256=hashlib.sha256(vector.tobytes()).hexdigest(),
            features=features,
        ),
    )


def launch(job, interpreter, controls):
    stem = Path(job["output"]).stem
    request = controls / (stem + ".json")
    write_json(request, job)
    env = dict(os.environ, **THREAD_ENV, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    if "package" in job:
        env["PYTHONPATH"] = job["package"]
    with (controls / (stem + ".log")).open("x", encoding="utf-8") as log:
        subprocess.run(
            [str(interpreter), __file__, "--worker", str(request)],
            env=env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=300,
        )


def coordinator(args):
    if not args.acknowledge_license:
        raise ValueError("Confirm the existing PAT1 data terms with --acknowledge-license.")
    output, fixture = args.output.resolve(), args.fixtures.resolve()
    if any((p / ".git").exists() for p in (output, *output.parents)):
        raise ValueError("Keep raw benchmark evidence outside Git.")
    load_inputs(fixture, ROOT)
    output.mkdir(parents=True, exist_ok=False)
    controls = output / "requests"
    controls.mkdir()
    wheels = dict(baseline1=args.baseline_wheel, candidate1=args.candidate_wheel)
    for engine, wheel in wheels.items():
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(output / engine)
    probe = output / "reference-environment.json"
    launch(dict(engine="reference-probe", output=str(probe)), args.reference_python, controls)
    engines = ("reference", "baseline1", "candidate1", "candidate8")
    write_json(
        output / "identity.json",
        dict(
            host=host_info(),
            native_python=str(args.native_python),
            reference_python=str(args.reference_python),
            wheel_sha256={k: sha(v) for k, v in wheels.items()},
            native_threads=[1, 8],
            thread_environment=THREAD_ENV,
            repeats=7,
            warmups_per_worker=1,
            source_sha256={
                p.name: sha(p)
                for p in (
                    Path(__file__),
                    Path(benchmark.__file__),
                    Path(parallel.__file__),
                    ROOT / "tools/profile_native_boundary.py",
                    ROOT / "tools/profile_native_memory.py",
                )
            },
            fixtures_sha256={p.name: sha(p) for p in fixture.iterdir() if p.is_file()},
        ),
    )
    summary = {}
    for i in range(7):
        for j, stage in enumerate(("L2", "L3")):
            shift = (i + j) % len(engines)
            for engine in engines[shift:] + engines[:shift]:
                path = output / f"{i}-{stage}-{engine}"
                job = dict(output=str(path), fixture=str(fixture), stage=stage, engine=engine)
                if engine == "reference":
                    job["reference_environment"] = str(probe)
                else:
                    key = "candidate1" if engine == "candidate8" else engine
                    job.update(
                        package=str(output / key), threads=8 if engine == "candidate8" else 1
                    )
                launch(
                    job,
                    args.reference_python if engine == "reference" else args.native_python,
                    controls,
                )
    for stage in ("L2", "L3"):
        rows = {}
        for engine in engines:
            results = [
                read_json(output / f"{i}-{stage}-{engine}" / "measure.json") for i in range(7)
            ]
            hashes = {r["ordered_f64_sha256"] for r in results}
            if len(hashes) != 1:
                raise ValueError("Repeated ordered PAT1 outputs differed.")
            rows[engine] = dict(
                median_ms=statistics.median(r["elapsed_ms"] for r in results),
                median_peak_rss_mib=statistics.median(r["peak_rss_bytes"] for r in results)
                / 1024**2,
                ordered_f64_sha256=hashes.pop(),
            )
        if len({rows[k]["ordered_f64_sha256"] for k in engines if k != "reference"}) != 1:
            raise ValueError("Baseline/candidate native PAT1 values differed.")
        summary[stage] = rows
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    for name in ("fixtures", "output", "baseline-wheel", "candidate-wheel", "reference-python"):
        parser.add_argument("--" + name, type=Path, required="--worker" not in sys.argv)
    parser.add_argument("--native-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--acknowledge-license", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(read_json(args.worker))
    else:
        coordinator(args)
