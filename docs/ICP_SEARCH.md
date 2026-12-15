# Exact ICP replay

The robust replay benchmark starts with saved synthetic depth frames. It times
model loading, index construction, fitting and report generation. It excludes
rendering, garbage collection before each call and writing the report to disk.

| Arm | Input points in eight frames | Main median | Updated median | Speedup |
|---|---:|---:|---:|---:|
| Left | 9,970 | 24.76 s | 5.44 s | 4.55× |
| Right | 9,897 | 17.25 s | 4.65 s | 3.71× |
| Dual | 13,169 | 13.52 s | 4.01 s | 3.37× |

Each row compares six pairs against [main at `3c15945`](https://github.com/chase6305/OmniCalibration/commit/3c159456b2aec0d8df4ccceab75dbb0187ed8d3b).
The order alternated between pairs. Speedup is the main median divided by
the updated median. Every pair agreed on all non-timing fields, including the chosen
solution, solver histories, diagnostics and proposed corrections. The
[measurements](results/icp_search.json) include individual timings, source and
input hashes, and the execution environment. These are workload-specific CPU
measurements on a shared Linux workstation with one logical CPU available to
each timed process.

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

The inner solve writes residuals and Jacobian blocks in frame order into arrays
of known size. It evaluates the six camera perturbations together within each
match group. Small three-dimensional cross products use fixed shapes during
forward kinematics and point-to-plane differentiation.

## Indexes and memory

[Triangle queries](../omnicalib/proximity.py) bound each search box by the
distance to a referenced vertex and any supplied limit. A vertex farther than
the largest limit cannot tighten any box. The [R-tree builder](../omnicalib/_rtree.py)
bulk-loads triangle bounds with up to 32 entries per node when the native array API
is available. Older installations use the trimesh builder.

Near convergence, a frame can reuse candidate face IDs for a static mesh.
For groups of at least 64 query rows, a tentative search expands each box by
0.5 mm on each side. Reuse requires every current box to fit inside its saved
box. Both new and reused candidates are clipped to the current inclusive box
intersections. This preserves the candidate set for each row, including empty rows.

Each solve budgets 8 MiB across frames for retained candidate arrays. A cache
fill that exceeds its allowance or one batch is discarded. Ordinary queries
stream complete rows with a target of 16,384 point–face pairs. One dense row
can exceed that target. Projection temporaries are released between batches.
Mesh indexes, solver arrays and temporary allocations are separate from the
cache allowance.

Six synthetic sphere queries used 320 or 1,280 faces and 2,000 or 10,000
points, with either a 20 mm limit or no limit. Projected coordinates,
distances and triangle IDs matched exactly. Median query speedups ranged
from 1.30× to 1.56× across eight alternating pairs per workload.

The table shows **peak resident memory for the whole process** on Linux.
Fresh workers started from a small launcher. The query compared 40,000 fixed
points against 1,280 faces without a distance limit. Its output hashes
matched, and peak RSS fell by 19.5%. The other rows measure three consecutive
left-arm replays in each worker, keeping the reports until after sampling.

| Workload | Main peak RSS | Updated peak RSS |
|---|---:|---:|
| Single query | 113.36 MiB | 91.25 MiB |
| Three replays, automatic GC | 343.59 MiB | 333.46 MiB |
| Three replays, full collection before each call | 267.74 MiB | 263.16 MiB |

All twelve reports from the memory experiment agree after excluding timings.
No tracked `Trimesh` objects remained after the final full collection in any worker.

## Regression coverage

The 14-scenario plan uses four fixed seeds (22001–22004). The baseline came
from an existing complete batch whose numerical sources, plan, configurations,
environment and 20 asset files matched the selected main revision and inputs.
The updated batch ran from a fresh source snapshot. Both batches passed the
audit. The comparison covered all 56 records with zero exceptions and zero
field changes after excluding only the source fingerprint, elapsed time and
rendering time.

Both versions accepted 52 trials and rejected all four unanchored left-arm
trials for rank deficiency. One **accepted** dual-arm quadratic-noise trial
(`dual_quadratic_axial`, seed 22003) still reached **0.13039°** maximum joint
error, above the 0.1° reference. The acceptance criteria are unchanged. These
experiments do not establish hardware accuracy.

The full reproduction produced nine matching JSON reports after excluding
timings and the verified location of the replayed dataset. All four NPZ archives
and the depth preview PNG matched byte for byte. An additional test builds a
moving arm and a fixed anchor from two boxes. It recovers the planted offset,
camera and scale, and compares every result field to a fresh search with the
original gate. This test requires no external robot assets.

The locked environment passed all 160 tests. The 65 focused tests also passed
with Rtree 1.3.0 on NumPy 1.26.4 and with Rtree 1.4.1 on NumPy 2.2.6. In the
core-only environment 101 tests passed and 59 skipped for missing simulation
dependencies.

## Reproduce the measurements

Use the locked environment and the external assets described in the
[README](../README.md). Run `bash scripts/reproduce.sh` in a fresh checkout to
generate the three datasets under `outputs/`. Choose a free logical CPU from
the process affinity mask and check available memory and system load first.

```bash
set -euo pipefail
base=3c159456b2aec0d8df4ccceab75dbb0187ed8d3b
assets="$(realpath ../HumanoidAssets/Marvin_M6_S_CCS_696_V4.0)"
run="$(mktemp -d "$PWD/outputs/icp-XXXXXXXX")"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_THREAD_LIMIT=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cpu=5  # Set this to an available CPU on your machine.
runner=(taskset -c "$cpu" nice -n 10 "$PWD/.venv/bin/python")

for mode in left right dual; do
  "${runner[@]}" scripts/benchmark_replay.py --baseline-ref "$base" \
    --datasets outputs --asset-root "$assets" --mode "$mode" --repeats 6 \
    --output "$run/replay_$mode.json"
done
"${runner[@]}" scripts/benchmark_proximity.py --baseline-ref "$base" \
  --repeats 8 --memory-points 40000 --output "$run/query.json"
"${runner[@]}" scripts/benchmark_lifetime.py --baseline-ref "$base" \
  --datasets outputs --asset-root "$assets" --mode left --repeats 3 \
  --output "$run/lifetime.json"
```

For the [frozen regression plan](../configs/benchmark_throughput.json), use two
separate source trees and the same asset directory. The numerical package for
each run must come from its own tree. The recorded candidate ran two scenarios
per process to limit retained rendering data. The following commands use that
schedule for both versions and summarize all 56 runs together.

```bash
mkdir "$run/base"
git archive "$base" omnicalib scripts configs pyproject.toml requirements-lock.txt \
  | tar -x -C "$run/base"
mapfile -t cases < <("${runner[@]}" -c '
import json
with open("configs/benchmark_throughput.json") as file:
    for case in json.load(file)["cases"]:
        print(case["id"])
')
for label in before after; do
  root="$PWD"
  if [[ "$label" == before ]]; then root="$run/base"; fi
  (
    export PYTHONPATH="$root"
    batch=("${runner[@]}" "$root/scripts/benchmark.py" --output "$run/$label")
    for ((i=0; i<${#cases[@]}; i+=2)); do
      "${batch[@]}" --plan "$root/configs/benchmark_throughput.json" \
        --asset-root "$assets" --resume --case "${cases[i]}" --case "${cases[i+1]}"
    done
    "${batch[@]}" --summarize-only
    "${runner[@]}" "$root/scripts/audit_results.py" "$run/$label"
  )
done
"${runner[@]}" scripts/compare_benchmarks.py "$run/before" "$run/after" \
  --output "$run/comparison.json"
```

See the [development guide](DEVELOPMENT.md#preserve-experiment-provenance) for
the exact comparison rules and [experiment guide](EXPERIMENTS.md) for
checkpointing and resuming a batch.
