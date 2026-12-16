# Exact ICP replay

This study measured the numerical code at `25480fc` with the replay
runner at `3a46130`. The [follow-up study](MODEL_REUSE.md) covers
fresh and repeated fits at `dde264a` and faster image cache lookups at
`e4d4ee8`. The [latest comparison](BATCHED_CALIBRATION.md) includes batched
kinematics, sparse image caching and partial R-tree updates. Each study uses
its own paired baseline to account for changing machine load.

On the three synthetic Marvin datasets, robust calibration took **1.30–1.95 s**
with the native triangle index. The same calls took **16.78–31.22 s** on
[main at `3c15945`](https://github.com/chase6305/OmniCalibration/commit/3c159456b2aec0d8df4ccceab75dbb0187ed8d3b).
The [measurement record](results/icp_acceleration.json) includes individual
replay times, build and input hashes, and the regression results.

| Arm | Observed points in eight frames | Main | Native | Speedup |
|---|---:|---:|---:|---:|
| Left | 9,970 | 31.222 s | 1.949 s | 16.02× |
| Right | 9,897 | 21.618 s | 1.296 s | 16.68× |
| Dual | 13,169 | 16.776 s | 1.295 s | 12.95× |

Each cell reports a median over six [paired replays](../scripts/benchmark_replay.py)
with alternating order on one logical CPU of a shared Ryzen 9 9950X. The
build used Python 3.10.0 and g++ 11.4.0. Timings include model loading,
index construction, fitting and report construction. Rendering, pre-call
garbage collection and writing the report are outside the timed region.
The estimator reads saved observations and leaves synthetic truth unloaded.

All three main-to-native commands saved their reports before a local shell
wrapper failed at exit. We verified the 36 call reports, three manifests
and six summary copies against the logged timings and input hashes.

## R-tree fallback and first revision

We forced the R-tree backend and measured four alternating pairs per arm
against the same main revision. This is the path used when compilation
is unavailable.

| Arm | Main → current R-tree | Speedup |
|---|---:|---:|
| Left | 32.684 → 5.822 s | 5.61× |
| Right | 24.012 → 5.107 s | 4.70× |
| Dual | 18.059 → 4.254 s | 4.25× |

We also compared each backend directly with the [first R-tree revision](results/icp_search.json)
(`e727f8d`). The native comparison used six alternating pairs per arm and
the forced R-tree comparison used four. Each comparison has its own
reference median. All **114 replay pairs** across the five comparisons
matched on every non-timing field.

| Arm | First → native | Speedup | First → current R-tree | Speedup |
|---|---:|---:|---:|---:|
| Left | 7.581 → 2.070 s | 3.66× | 7.294 → 5.558 s | 1.31× |
| Right | 5.851 → 1.439 s | 4.07× | 5.789 → 4.385 s | 1.32× |
| Dual | 5.153 → 1.433 s | 3.60× | 5.464 → 4.296 s | 1.27× |

## Increment over the previous native revision

Both implementations used their own checked native binaries. We compared
the previous revision (`5683608`) with the current code in three blocks
of six alternating pairs per arm. The right-arm timings in the first block
varied enough to justify the two additional blocks. The table includes
all blocks. Speedup is the ratio of the two medians. The last column counts
pairs in which the current revision took less time.

| Arm | Previous native → current native | Speedup | Faster pairs |
|---|---:|---:|---:|
| Left | 2.161 → 1.964 s | 1.10× | 15/18 |
| Right | 1.448 → 1.353 s | 1.07× | 15/18 |
| Dual | 1.512 → 1.357 s | 1.11× | 17/18 |

Absolute timings varied with the load on the shared machine. Compare
implementations within the same series.

## Memory and rendering

In [three consecutive left-arm replays](../scripts/benchmark_lifetime.py)
per process, whole-process peak RSS went from 343.62 to 231.31 MiB with
default garbage collection. Collecting before every call gave 268.65 and
199.67 MiB, respectively. Each of the four combinations ran in its own
worker. All 12 reports agreed after removing timings.

For an isolated [40,000-point query](../scripts/benchmark_proximity.py)
against 1,280 triangles with no distance limit, peak RSS dropped from
113.02 to 80.48 MiB with native search. In a separate R-tree comparison
it dropped from 113.54 to 91.35 MiB. All four output digests matched.

[Uncached rendering](../scripts/benchmark_render.py) used four alternating
pairs of fresh processes per arm. Each process rendered eight 160 × 120
frames with Embree. Times are medians of the eight-frame totals, excluding
loading. RSS is the median whole-process peak, including loading. Link
names, IDs, depth and camera normals matched across all 24 poses.

| Arm | Main | Current | Speedup | Main → current peak RSS |
|---|---:|---:|---:|---:|
| Left | 2.686 s | 1.772 s | 1.52× | 404.30 → 220.37 MiB |
| Right | 2.760 s | 1.692 s | 1.63× | 400.88 → 220.93 MiB |
| Dual | 4.707 s | 2.745 s | 1.71× | 571.41 → 310.54 MiB |

## Select the search backend

The [build](../setup.py) tries to compile a single-threaded C++11 extension
with the CPython headers. The [loader](../omnicalib/proximity.py) requires
a local binary with a matching source digest. The locked environment provides
the Python dependencies for either path. Check which one will run.

```bash
.venv/bin/python -c 'from omnicalib.proximity import triangle_backend; print(triangle_backend())'
```

A result of `native` includes the binary SHA-256. Missing, stale or disabled
extensions select `rtree`. Set `OMNICALIB_DISABLE_NATIVE=1` before installing
to skip compilation, or before launching Python to force the fallback for
that process. Reinstall after editing the C++ source. The renderer's choice
of Embree or R-tree is independent.

## How a match is refreshed

A projection from the last iteration is a point on a rigid link. Move that point
with the link's **current** pose, and transform the corresponding observation
with the current camera pose and depth scale. Their distance bounds the distance
to the closest surface anywhere on the robot.

- [Frame matching](../omnicalib/upper.py) uses the smaller of this distance
  (with a `1e-10` m margin) and the current distance gate. It queries competing links
  that can improve the result. It recomputes the projection and normal, so a
  point can switch links. An unresolved row with a tightened bound is searched
  again at the original gate.
- Rejected and trimmed points start at the full gate on the next iteration.
  The gate remains strict. An exact tie preserves the first surface in model
  order and then the lowest face ID on that surface.
- During camera initialization only independent links supply residuals.
  Observations beyond every anchor's bounding box by at least the gate can be
  skipped. All links still compete for the remaining observations.
- The solver stores the latest matches by frame. A continuation or camera
  retry starts a new search history. The sampled matcher uses its existing
  point-cloud search.

Forward kinematics follows the observed links and their ancestors, keeping
the full joint state for mimic dependencies and frame-specific fixed positions.
Each mimic chain resolves once to a driving joint, multiplier and offset.
The solver propagates only the requested joint derivatives in their original
column order and memory layout. Independent links have zero joint derivatives
but still contribute to the camera fit.

The camera derivative calculation evaluates both endpoints of all six
central differences together. It subtracts the poses before applying the
nominal transform. Only the three rotation perturbations require a matrix
product for every point.

The inner solver batches adjacent groups within a frame. Single-row products
stay separate to preserve matrix-vector rounding. It stops adding groups at
4,096 points and leaves larger individual groups intact. Residuals and
Jacobian rows keep their association order. Diagonal depth and shared encoder
whitening use a single independent output so robust losses can modify it.

## Candidate bounds and memory

Both paths use inclusive boxes. Each radius is the smaller of the supplied
limit and the nearest referenced vertex distance, plus `1e-10` m. An orphan
vertex cannot tighten a search. A bounded query can return a more distant
candidate when no projection lies within the bound. The ICP matcher checks
the actual distances before accepting a result.

- The [native hierarchy](../omnicalib/_bvh.cpp) splits on face-box centers,
  with a median fallback for clustered data. It visits the nearer child first.
  The current version checks all six box boundaries together and uses
  a leaf size of 32, up from 16 in the original measurements below.
  Each closer vertex belongs to a face overlapping the current box, so the
  traversal can tighten the radius as it goes. It projects and reduces hits
  in each leaf without storing point–face pairs. A provisional winner outside
  the final box triggers a fresh search at the final radius. This matters for
  very small triangles near the projection tolerance. During ICP the native
  search also tests the link box against the current best distance. It returns
  only strictly closer hits within the supplied limit, along with their
  original row numbers. The final comparison uses distances after the square
  root so ties agree with the dense query.
- The [R-tree path](../omnicalib/_rtree.py) uses a separate vertex index.
  Where supported, it bulk-loads up to 32 entries per node and orders axes
  by the mean face width relative to the mesh span. Queries keep the original
  XYZ coordinates. Older installations use the Trimesh builder.
- Each solve allows 8 MiB across frames for R-tree candidate arrays. Groups
  with at least 24 rows can retain a batch padded by 0.5 mm per side.
  When a batch changes, ICP uses the original observation numbers to locate
  possible matches. A row can be reused only if its new box fits inside the
  saved one. With at least 12 reusable rows and enough space, the tree only
  needs to handle the remaining rows. Fresh and reused groups are clipped
  to the same inclusive bounds. Oversized batches use streaming, targeting
  16,384 pairs at a time and keeping a single denser row intact.

Both paths interpret a face with a repeated first vertex `[A, A, C]` as
`[A, C, A]` to project onto the remaining segment without a zero denominator.
The source mesh, face IDs and normals stay unchanged. The asset adapter
shares geometry between independent random draws and releases its temporary
mesh caches after fitting. The solver leaves caller-owned meshes intact.

## Rendering and reuse

The [renderer](../omnicalib/render.py) transforms vertices in link order and
keeps face boundaries for label lookup. Embree identifies first hits. Only
hit planes and normals need double-precision evaluation. Near and far clipping
still apply to the first intersection's optical depth. A complete miss yields
an empty depth image with background labels on either backend.

The benchmark flag `--render-cache-mib N` enables a process-local cache of
clean depth, link IDs and camera normals. It defaults to zero. The original
cache looked up posed triangles. Since `e4d4ee8`, the renderer fingerprints
the local geometry and camera once per fixed sequence, then checks actual
link transforms, intrinsics and backend before assembling the world mesh.
See the [original hit timings](MODEL_REUSE.md#image-cache-hits) and
[sparse storage measurements](BATCHED_CALIBRATION.md#clean-depth-images).
Hits return independent copies. Noise, selection and fitting run separately
for every case. The limit covers retained pixels and their indices. Meshes,
solver arrays, transient copies and cache bookkeeping need additional memory.

## Regression coverage

The [14-scenario plan](../configs/benchmark_throughput.json) uses seeds
22001–22004. We compared the archived main batch with two fresh batches
of 56 cases each, one per search backend. All three passed independent
audits with matching configurations, environment and 20 asset files.
Each candidate batch ran in a single process with a 128 MiB render cache
and recorded 224 hits, 144 misses and 99,532,800 retained pixel bytes.

All three pairwise comparisons found zero exceptions and zero differences
after excluding the source fingerprint, elapsed time and rendering time.
Solver histories, diagnostics and proposals matched. Each batch accepted 52
trials and rejected all four unanchored left-arm trials for rank deficiency.
The accepted dual-arm quadratic-noise trial with seed 22003 still reached
**0.13039°** maximum joint error, above the 0.1° reference. These synthetic
tests do not establish hardware accuracy.

### Additional historical comparisons

The native backend also replayed two older suites against the frozen
v0.3.2 snapshots at `3933a7d` and `2c06498`. We audited each batch and
compared all three pairs of implementations for each suite. Every
comparison had zero changed data fields and zero exceptions, using the
same exclusions as above. Each native suite ran in a separate process
with a 256 MiB limit for cached clean pixel arrays.

| Plan | Seeds | Trials | Accepted | Rejected | Verified asset files |
|---|---|---:|---:|---:|---:|
| [20 scenarios](../configs/benchmark_final.json) | 12001–12010, 12012, 12014 | 240 | 224 | 16 | 19 |
| [8 budget scenarios](../configs/benchmark_budget_v032.json) | 18001–18008 | 64 | 56 | 8 | 18 |

The [earlier comparison](READABILITY.md) stopped with 239 of 240 baseline
records. We ran only the missing `dual_quadratic_axial` seed 12003 under
`3933a7d`, then merged it with the other 239 records in a new directory.
All three versions rejected that trial for lack of ICP convergence after
35 iterations. The 16 rejections in this suite include 12 rank-deficient
fits, three failures to converge and one rejection for
residuals inconsistent with the noise model.

The budget suite rejected eight unanchored fits. The accepted dual-arm trial
at seed 18007 still reached **0.20102°** maximum joint error. These replays
reuse previous evaluation seeds. See the [original budget study](BUDGET_v032.md)
for the accuracy limitations.

We also selected five of these trials for a direct check against main
and the current R-tree implementation. We retained each case's settings
and disabled the render cache for the two new runs per trial. Both agreed
with the corresponding native records on every non-timing data field.

| Case | Seeds | Decision |
|---|---|---|
| `dual_quadratic_axial` | 12003, 12007, 12009 | Rejected for lack of ICP convergence |
| `dual_quadratic_isotropic` | 12012 | Rejected for residual noise inconsistency |
| `dual_quadratic_axial` | 18007 | Accepted above the 0.1° reference |

### Other checks

The full reproduction matched nine JSON reports after excluding timings and
the verified location of the replayed dataset. Four NPZ archives and the
depth preview PNG matched byte for byte. The [cold-search test](../tests/test_triangle_icp.py)
also compares a complete joint, camera and scale fit against fresh searches
at the original gate without requiring robot assets.

The locked environment passed **219 tests**. Trimesh 4.4.0 passed 101
focused tests. Each of three additional environments passed 165 focused
tests, covering Rtree 1.3.0, NumPy 2.2.6, and Python 3.12.14 with NumPy
2.5.5. Under Python 3.12, we also replayed each saved dataset once on main
and once on each current backend. The three implementations agreed within
that environment. These separate checks are excluded from the timing tables.
In a core-only environment 125 tests passed and 86 skipped.
We also checked wheel, editable and compiler-free installations. With
AddressSanitizer and UndefinedBehaviorSanitizer enabled, 52 focused tests
passed. Dense and filtered queries each matched their reference on 23,688
rows across 168 generated meshes. In separate differential tests, 198
randomized scenes matched main across 224,352 query rows and 336,528
frame-matching inputs.

## Batch statistics and resume

We merged two shards containing 55 records. Resuming computed just the
missing case, and a second resume reused all 56. A switch to the other
backend was rejected before writing. Merging shards with different
dependency versions also stops before any writes.

The [merge script](../scripts/merge_benchmarks.py) publishes the exact bytes
it decoded after checking for duplicate JSON keys and non-finite numbers.
Legacy records with either issue still go through the original JSON
normalization step. Each checkpoint is replaced atomically.

We split 400 archived v0.3.0 trials into two disjoint shards of 200.
Merging into a fresh directory took **0.874 s** at `8e3272b` and **0.200 s**
at `72e7182` (4.38×). These medians use six alternating pairs of fresh
processes on one CPU after imports. They include reading, aggregation,
copying the snapshot and writing the outputs. Median peak RSS was
69.93 MiB for both versions. Checkpoints and snapshot files matched byte
for byte. Metadata matched after excluding the merge timestamp. Giving each
version two copies of the same batch also preserved all records and
skipped all duplicates for the 56-, 64- and 240-trial plans.

During `--resume` the runner extracts the statistics while verifying each
checkpoint. It keeps the samples in memory and adds them in plan order.
The detailed fit history and covariance stay in the checkpoint files.
Recorded exceptions still count as failed runs.
A case filter limits aggregation while validation covers the whole batch.

For a fully cached 240-trial batch, median time fell from **0.162 to
0.097 s** (1.67×) between `244ee3f` and `b0e7115`. We ran six alternating
pairs in fresh processes on one CPU. Timings cover input verification and
writing the manifest and summary after imports. No fits ran. Median peak
RSS was 68.80 and 68.68 MiB. All checkpoint bytes were unchanged. Summaries
matched after removing the resume timestamp and making four verified
snapshot paths relative to each batch. The same comparison passed for
12 and 24 selected records. All 400 intermediate summaries for the archive
below also matched the earlier runner. The merge, resume and comparison tests
passed in four additional environments, 39 tests in each.

The [batch comparator](../scripts/compare_benchmarks.py) reads one pair of
histories at a time in case and seed order. It checks identity from the JSON
and holds paths for records that arrive out of order. A second check on
reading each deferred file catches changes to its identity or source.
For a self-comparison of 400 archived trials, median process peak RSS fell
from 127.25 to 33.50 MiB and median time from 0.616 to 0.465 s. Four
alternating pairs of fresh processes produced identical reports. Timings
cover parsing, validation and comparison after imports.

The [benchmark runner](../scripts/benchmark.py) at `3c97387` retains the samples
needed for each statistic and recalculates only changed cases. We replayed
the 400 archived [v0.3.0 trials](../configs/benchmark_final.json) in filename
order, reading each JSON file and serializing the cumulative group statistics
with sorted keys. All 400 intermediate summaries matched the previous runner
(`0654c5a`). Across four alternating pairs of fresh processes, median time
fell from 2.631 to 0.323 s and median peak RSS from 114.92 to 68.55 MiB.
These figures exclude fitting and checkpoint writes. The command-line
summary and merge results also matched across four batches totaling 732
records, including a duplicate of every record in the merge inputs.

## Report generation

The validation report counts every trial and retains only the examples
it will display. The plots keep their input values, and the supplementary
report reuses its CSV rows. The full histories remain in the run files.

| Output | Trials | Peak process RSS | Time after imports |
|---|---:|---:|---:|
| [Validation Markdown](../scripts/write_validation_report.py) | 400 | 58.75 → 13.50 MiB | 0.153 → 0.097 s |
| [Recovery and acceptance plots](../scripts/plot_benchmark.py) | 400 | 141.11 → 94.50 MiB | 0.875 → 0.758 s |
| [Supplementary report and figures](../scripts/write_supplement_report.py) | 298 | 116.76 → 82.51 MiB | 0.786 → 0.712 s |

Each row compares `ed346aa` with `2725635` over four alternating pairs of
fresh processes on one CPU. Medians include writing the outputs. The first
two commands use the same v0.3.0 archive. The third covers five studies.

We fixed timestamps and SVG identifiers in the comparison harness and
checked all 16 Markdown, CSV, JSON, PNG and SVG files byte for byte.
All matched in the locked environment and in two additional environments
with NumPy 2.2.6 and 2.5.5, comparing within each environment. The plots
used Matplotlib 3.10.9. Normal runs keep their usual timestamps and IDs.

## Reproduce the measurements

For the historical measurements, use a separate checkout at `3a46130`
with the [locked environment and external assets](../README.md). See
[the latest comparison](BATCHED_CALIBRATION.md#reproduction) for current
commands. Run `bash scripts/reproduce.sh` to create the datasets. Choose a
free logical CPU after checking available memory and system load. The scripts
execute archived Python code from the selected revisions, so use trusted
local commits. The main and first revisions predate the C++ extension.
An archive of a later revision also uses R-tree by default because Git
stores only source. For a native comparison, supply a trusted binary built
from the same revision with `--baseline-extension`. The scripts check that
the baseline loaded that binary and record both backends in the report.

```bash
set -euo pipefail
base=3c159456b2aec0d8df4ccceab75dbb0187ed8d3b
first=e727f8d60719f6d19333a6a452d315efc1485dc5
assets="$(realpath ../HumanoidAssets/Marvin_M6_S_CCS_696_V4.0)"
run="$(mktemp -d "$PWD/outputs/icp-XXXXXXXX")"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_THREAD_LIMIT=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cpu=5  # Set this to an available CPU on your machine.
runner=(taskset -c "$cpu" nice -n 10 "$PWD/.venv/bin/python")
inputs=(--datasets outputs --asset-root "$assets")
"${runner[@]}" -c 'from omnicalib.proximity import triangle_backend; assert triangle_backend()["name"] == "native"'

for mode in left right dual; do
  for ref in "$base" "$first"; do
    "${runner[@]}" scripts/benchmark_replay.py --baseline-ref "$ref" \
      "${inputs[@]}" --mode "$mode" --repeats 6 --output "$run/${ref}_$mode.json"
    OMNICALIB_DISABLE_NATIVE=1 "${runner[@]}" scripts/benchmark_replay.py \
      --baseline-ref "$ref" "${inputs[@]}" --mode "$mode" --repeats 4 \
      --output "$run/rtree_${ref}_$mode.json"
  done
  "${runner[@]}" scripts/benchmark_render.py --baseline-ref "$base" \
    "${inputs[@]}" --mode "$mode" --repeats 4 --output "$run/render_$mode.json"
done
for disable in 0 1; do
  OMNICALIB_DISABLE_NATIVE="$disable" "${runner[@]}" scripts/benchmark_proximity.py \
    --baseline-ref "$base" --repeats 8 --memory-points 40000 \
    --output "$run/query_$disable.json"
done
"${runner[@]}" scripts/benchmark_lifetime.py --baseline-ref "$base" \
  "${inputs[@]}" --mode left --repeats 3 --output "$run/lifetime.json"
```

To measure the previous native revision, build it in a separate directory
with the same interpreter and compiler. The following commands use the
variables from the previous block. Keep the three blocks of results and
pool the 18 pairs for each arm.

```bash
prior=568360887220fd03543652206dc0ce793c070b01
mkdir "$run/previous"
git archive "$prior" omnicalib setup.py pyproject.toml | tar -x -C "$run/previous"
UV_CONCURRENT_BUILDS=1 taskset -c "$cpu" nice -n 10 uv pip install \
  --python "$PWD/.venv/bin/python" --no-deps --target "$run/previous-build" "$run/previous"
extension=("$run/previous-build"/omnicalib/_bvh*.so)
[[ ${#extension[@]} -eq 1 && -f "${extension[0]}" ]]
for block in 1 2 3; do
  for mode in left right dual; do
    "${runner[@]}" scripts/benchmark_replay.py --baseline-ref "$prior" \
      --baseline-extension "${extension[0]}" "${inputs[@]}" --mode "$mode" \
      --repeats 6 --output "$run/prior_${block}_$mode.json"
  done
done
```

For a fresh regression comparison, use the same asset directory and separate
source trees. The older renderer can retain large meshes. Running two cases
per process limits memory use when rebuilding that baseline.

```bash
mkdir "$run/base"
git archive "$base" omnicalib scripts configs pyproject.toml requirements-lock.txt \
  | tar -x -C "$run/base"
(
  export PYTHONPATH="$run/base"
  mapfile -t cases < <("${runner[@]}" -c '
import json
with open("configs/benchmark_throughput.json") as file:
    for case in json.load(file)["cases"]:
        print(case["id"])
')
  batch=("${runner[@]}" "$run/base/scripts/benchmark.py" --output "$run/before")
  for ((i=0; i<${#cases[@]}; i+=2)); do
    "${batch[@]}" --plan "$run/base/configs/benchmark_throughput.json" \
      --asset-root "$assets" --resume --case "${cases[i]}" --case "${cases[i+1]}"
  done
  "${batch[@]}" --summarize-only
  "${runner[@]}" "$run/base/scripts/audit_results.py" "$run/before"
)
for disable in 0 1; do
  after="$run/after_$disable"
  OMNICALIB_DISABLE_NATIVE="$disable" "${runner[@]}" scripts/benchmark.py \
    --plan configs/benchmark_throughput.json --asset-root "$assets" \
    --output "$after" --render-cache-mib 128
  "${runner[@]}" scripts/audit_results.py "$after"
  "${runner[@]}" scripts/compare_benchmarks.py "$run/before" "$after" \
    --output "$run/comparison_$disable.json"
done
```

To repeat the extended comparison with the archived v0.3.2 batches,
select the same seeds as the table. Each reference directory needs a
complete batch and its source snapshot. Use the same asset paths on both
sides. The example below reads two local batches from the original
refactor run and writes fresh candidate directories.

Raw batches are not in Git. To rebuild a reference, use the separate source
tree procedure above with `2c06498` or `3933a7d` in place of `$base`. Supply
the corresponding plan from that tree and the explicit `--seeds` list below
to every case invocation. Use a new directory for each revision and plan,
then point `reference` to that directory. The historical implementations
can take several minutes per case and seed.

```bash
for suite in final budget_v032; do
  if [[ "$suite" == final ]]; then
    seeds=({12001..12010} 12012 12014)
    reference="outputs/readability/wide_after_partial"
  else
    seeds=({18001..18008})
    reference="outputs/readability/budget_complete"
  fi
  candidate="$run/replay_$suite"
  "${runner[@]}" scripts/benchmark.py --plan "configs/benchmark_$suite.json" \
    --asset-root "$assets" --output "$candidate" --seeds "${seeds[@]}" --render-cache-mib 256
  "${runner[@]}" scripts/audit_results.py "$reference" --output "$run/reference_$suite.json"
  "${runner[@]}" scripts/audit_results.py "$candidate"
  "${runner[@]}" scripts/compare_benchmarks.py "$reference" "$candidate" \
    --output "$run/compare_$suite.json"
done
```

See the [development guide](DEVELOPMENT.md#preserve-experiment-provenance)
for source fingerprints and the [experiment guide](EXPERIMENTS.md) for
checkpoint and resume behavior.
