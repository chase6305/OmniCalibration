# Exact ICP replay

The [robust replay](../scripts/benchmark_replay.py) fits saved synthetic
observations. It measures model loading, index construction, fitting and report
construction. Rendering, pre-call garbage collection and writing the report
are outside the timed region. The estimator reads observations and leaves
synthetic truth unloaded.

The first [R-tree measurements](results/icp_search.json) cover
[revision `e727f8d`](https://github.com/chase6305/OmniCalibration/commit/e727f8d60719f6d19333a6a452d315efc1485dc5).
The current implementation includes a separate optional native search path,
a revised R-tree fallback and an uncached rendering benchmark.

The two implementations ran on one logical CPU, alternating order across
six pairs per mode. These are medians of full replay calls. The candidate
used the native hierarchy. Each pair agreed on all non-timing report fields.

| Arm | First R-tree revision | Current | Speedup |
|---|---:|---:|---:|
| Left | 5.44 s | 1.51 s | 3.61× |
| Right | 4.29 s | 1.02 s | 4.19× |
| Dual | 3.85 s | 1.07 s | 3.60× |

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
  Each closer vertex belongs to a face overlapping the current box, so the
  traversal can tighten the radius as it goes. It projects and reduces hits
  in each leaf without storing point–face pairs. A provisional winner outside
  the final box triggers a fresh search at the final radius. This matters for
  very small triangles near the projection tolerance.
- The [R-tree path](../omnicalib/_rtree.py) uses a separate vertex index.
  Where supported, it bulk-loads up to 32 entries per node and orders axes
  by the mean face width relative to the mesh span. Queries keep the original
  XYZ coordinates. Older installations use the Trimesh builder.
- Each solve allows 8 MiB across frames for R-tree candidate arrays. A group
  of at least 64 rows can retain a batch with 0.5 mm of padding per side.
  Reuse requires every new box to fit its saved box. Fresh and reused batches
  are clipped to the same inclusive bounds. An oversized cache fill falls
  back to streaming. The projection target is 16,384 pairs per batch, with
  a single denser row kept intact.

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
clean depth, link IDs and camera normals. It defaults to zero. Keys include
the posed vertex and face bytes, link boundaries, geometry scale, camera
pose, intrinsics and backend. Hits return independent copies. Noise,
selection and fitting run separately for every case. The limit covers retained
pixel arrays only. Meshes, solver arrays, transient copies and cache bookkeeping
need additional memory.

## Regression coverage

The [14-scenario plan](../configs/benchmark_throughput.json) uses seeds
22001–22004. The existing main batch and a fresh run of all 56 cases passed
independent audits. The two batches had matching configurations, environment
and 20 asset files. The candidate ran in one process with a 128 MiB render
cache. It recorded 224 hits, 144 misses and 99,532,800 retained pixel bytes.

The comparison found no exceptions and no differing data after excluding
the source fingerprint, elapsed time and rendering time. This includes
solver histories, diagnostics and proposals. Both versions accepted 52
trials and rejected all four unanchored left-arm trials for rank deficiency.
The accepted dual-arm quadratic-noise trial with seed 22003 still reached
**0.13039°** maximum joint error, above the 0.1° reference. These synthetic
tests do not establish hardware accuracy.

The full reproduction matched nine JSON reports after excluding timings and
the verified location of the replayed dataset. Four NPZ archives and the
depth preview PNG matched byte for byte. The [cold-search test](../tests/test_triangle_icp.py)
also compares a complete joint, camera and scale fit against fresh searches
at the original gate without requiring robot assets.

The locked environment passed **194 tests**. The same 116 focused tests
passed with Rtree 1.3.0, with NumPy 2.2.6, and with Python 3.12.14 and
NumPy 2.5.5. In a core-only environment 110 tests passed and 82 skipped.
The optional extension was also checked in wheel, editable and compiler-free
installations.

## Reproduce the measurements

Use the [locked environment and external assets](../README.md). From a fresh
checkout run `bash scripts/reproduce.sh` to create the datasets. Choose a
free logical CPU after checking available memory and system load. The scripts
execute archived Python code from the selected revisions, so use trusted
local commits. Both reference revisions here predate the C++ extension.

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
  done
  OMNICALIB_DISABLE_NATIVE=1 "${runner[@]}" scripts/benchmark_replay.py \
    --baseline-ref "$first" "${inputs[@]}" --mode "$mode" --repeats 4 \
    --output "$run/rtree_$mode.json"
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
"${runner[@]}" scripts/benchmark.py --plan configs/benchmark_throughput.json \
  --asset-root "$assets" --output "$run/after" --render-cache-mib 128
"${runner[@]}" scripts/audit_results.py "$run/after"
"${runner[@]}" scripts/compare_benchmarks.py "$run/before" "$run/after" \
  --output "$run/comparison.json"
```

See the [development guide](DEVELOPMENT.md#preserve-experiment-provenance)
for source fingerprints and the [experiment guide](EXPERIMENTS.md) for
checkpoint and resume behavior.
