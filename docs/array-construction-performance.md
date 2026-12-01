# Prepared-array extraction on the public PAT1 CT

The Windows `d1cc19f` baseline spent 57.04 ms constructing the image, 27.81 ms constructing the mask and 12.70 ms constructing the sample in a seven-repeat stage profile. Feature computation took 103.73 ms. The image and mask factories serialized complete volumes to JSON to validate geometry, then decoded the same values. The prepared-array candidate validates the header and shape in Rust, detaches C-contiguous numeric arrays at construction, and passes those buffers to the existing immutable native sample owner. Full-volume dictionaries are materialized when a caller asks for them.

The public `.array` on a standalone volume remains independently writable, and `.to_dict()` preserves serializable lists with explicit nonfinite markers. Sample views retain their existing read-only ownership. Direct dictionary constructors and custom serializers continue through the validated gateway. The numerical formulas and the ordering of feature reductions are unchanged.

## What the timings measure

The baseline and array-only candidate were built in release mode from the same parent revision. The table reports medians on one Windows x86-64 Intel Core Ultra 9 285K machine. Each cell has seven fresh worker processes and one warmup per process. The runner rotates backend order within each L2/L3 round. L2 includes image, mask and sample construction from the frozen tight crop and all 66 feature columns. L3 reads the original NIfTI files, prepares the same ROI, extracts features and exports the tables. Each call handles one source record.

| Implementation | L2 median ms | L2 peak RSS MiB | L3 median ms | L3 peak RSS MiB |
|---|---:|---:|---:|---:|
| Frozen PyRadiomics 3.0.1, 1 thread | 162.918 | 139.105 | 230.918 | 143.148 |
| Native baseline, 1 thread | 209.077 | 112.211 | 184.986 | 117.301 |
| Native array-only candidate, 1 thread | 107.680 | 82.965 | 183.619 | 117.625 |
| Native array-only candidate, 8 feature threads | 43.456 | 83.574 | 118.136 | 118.043 |

All 56 timed and 56 warmup feature vectors met the original frozen per-column tolerances. Ordered native values were byte-identical across the baseline, candidate and both thread settings. Peak RSS is the median worker lifetime resident high-water mark. At one thread the L2 speed ratio against the reference was 1.513脳, narrowly above the 1.5脳 target on this machine, with a 26% lower peak RSS than the native baseline. L3 at one thread was 1.258脳 the reference for this array-only candidate.

Five additional frozen L2 rows, each processing 16 ROIs, passed the same numerical checks in seven reference/candidate pairs. Their single-threaded reference/candidate time ratios were 3.77脳 and 3.50脳 for the two synthetic 2D sizes, 2.40脳 and 1.88脳 for the two synthetic 3D sizes, and 3.90脳 for the IBSI digital phantom. Each of the 35 frozen selective-family L1 rows also passed a separate untimed two-backend comparison. The [machine-readable aggregate](../benchmarks/results/pat1-array-construction-20261201/summary.json) contains the run date, wheel and source hashes, medians, dispersion, verification counts and raw-receipt digests. The [historical v2 report](radiomics-benchmark-v2-results.md) retains the complete earlier grid.

## Combined reader and array candidate

The second candidate adds bulk scalar NIfTI decoding to the array change. An independent run used the public driver below and the same four configurations, with one warmup and seven fresh timed processes per stage/backend.

| Implementation | L2 median ms | L2 peak RSS MiB | L3 median ms | L3 peak RSS MiB |
|---|---:|---:|---:|---:|
| Frozen PyRadiomics 3.0.1, 1 thread | 162.435 | 139.617 | 222.025 | 143.301 |
| Native baseline, 1 thread | 210.336 | 112.586 | 184.337 | 117.512 |
| Native combined candidate, 1 thread | 107.285 | 82.863 | 173.444 | 117.602 |
| Native combined candidate, 8 feature threads | 42.565 | 83.574 | 108.469 | 117.891 |

The combined single-threaded candidate measured 1.514× reference speed on L2 and 1.280× on L3. L3 remained below the 1.5× single-thread speed target. With eight feature threads the ratios were 3.816× and 2.047×, respectively, against the single-threaded reference. All 66 values passed on every warmup and timed call. The baseline and both candidate thread settings produced byte-identical native vectors. The aggregate records the two runs with separate wheel, source and receipt hashes.

## Repeat the PAT1 comparison

Use the existing [frozen fixture preparation](benchmark-radiomics-runner.md), two built wheels compatible with the same native Python interpreter, and the isolated public PyRadiomics 3.0.1 reference environment. The `--fixtures` argument names the `public_ct_pat1` directory beneath the prepared manifest. The coordinator, native interpreter and reference interpreter need the dependencies used by the existing benchmark workers. `--acknowledge-license` confirms the [PAT1 data terms](../golden/public_ct_v1/LICENSE_NOTICE.md).

```powershell
python tools/benchmark_pat1_candidate.py --fixtures <fixture-root>/public_ct_pat1 --baseline-wheel <baseline.whl> --candidate-wheel <candidate.whl> --native-python <native-python> --reference-python <reference-python> --output <new-external-directory> --acknowledge-license
```

The helper extracts each wheel into its own output folder for the native workers, validates frozen inputs and reference binaries, and saves the actual feature values, ordered hashes, timing, RSS and request logs outside Git. Eight native feature threads and the single-threaded reference have different CPU budgets. Seven repeats on one CT do not establish scaling across datasets or machines. Identifying, distributing or reusing real images remains subject to the data source's terms.
