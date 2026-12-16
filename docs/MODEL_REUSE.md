# Model reuse across calibration calls

The timings here describe `dde264a` and `e4d4ee8`. For the later solver
changes and the cost of storing sparse images, see
[Batched calibration](BATCHED_CALIBRATION.md). For peak memory after
the loader update, see [Mesh loading](MESH_LOADING.md).

For repeated fits of the same robot, pass a [ModelCache](../omnicalib/assets.py)
to `calibrate_dataset` or `run_asset_demo`. Use one instance per sequential
worker. The first call loads the meshes. A triangle fit builds its search
indices on demand. Later calls can reuse both after verifying the inputs.
The default is to load a fresh model for each fit. Keep the input files
stable for the duration of each call.

```python
from omnicalib.assets import ModelCache, calibrate_dataset

def replay_left(datasets):
    cache = ModelCache()
    for path in datasets:
        yield calibrate_dataset("configs/marvin_left.json", path, model_cache=cache)
```

The cache keeps one model. A different URDF, link order or geometry
selection replaces it. Each lookup checks the URDF digest, resolves mesh
paths again and checks their SHA-256 digests. This covers content changes
under an unchanged filename and symbolic links that now point elsewhere.
Reuse is limited to STL and self-contained GLB 2 files with a supported
JSON header. The loader skips reuse for any buffer or image URI, declared GLB
extensions, JSON chunks over 1 MiB and other mesh formats.

Each call loads or generates its own observations, draws new samples in
source face order and starts an independent fit. The cache retains mesh
arrays and indices between fits. Call `cache.clear()` to release them.
Its memory is separate from the [clean image cache](ICP_SEARCH.md#rendering-and-reuse).

For synthetic sweeps, add `--reuse-model` to [benchmark.py](../scripts/benchmark.py).
Each process starts empty and prints its hit and miss counts. The manifest
retains the set of modes used across resumes and merges. Checkpoints still
require a matching numerical source and triangle backend.

## Saved-observation results

We measured the same eight-frame synthetic Marvin inputs as the
[earlier replay study](ICP_SEARCH.md). The replay timings include model
preparation, fitting and report construction. Rendering, pre-call
garbage collection and report writes are outside the timed call. Each
comparison alternates the order on one logical CPU of a shared Ryzen 9
9950X. Speedups divide the two medians from the same series. System load
varied between series. See the [measurements](results/model_reuse.json)
for individual times, input digests and build details.

### Default calls against main

Each fit loaded the model and constructed the index. We compared
`dde264a` with main at `3c15945` over six pairs per arm with the native
extension and four pairs per arm with R-tree search. All 30 pairs
matched on every non-timing field. The later image update at `e4d4ee8`
left the saved-observation calibration code unchanged.

| Arm | Main → native | Speedup | Main → R-tree | Speedup |
|---|---:|---:|---:|---:|
| Left | 23.804 → 1.323 s | 18.00× | 23.393 → 4.072 s | 5.74× |
| Right | 17.826 → 0.969 s | 18.40× | 16.358 → 3.325 s | 4.92× |
| Dual | 13.511 → 0.968 s | 13.95× | 12.615 → 2.965 s | 4.25× |

### Repeated calls against the previous implementation

Both sides used the same verified native binary. We compared
`9a6741e` loading a fresh model with `dde264a` reusing a model. Each
candidate series starts empty and includes the first load and eleven
hits. All 36 pairs matched on every non-timing field.

| Arm | Reload → reuse | Median time saved | Faster pairs |
|---|---:|---:|---:|
| Left | 1.298 → 1.184 s | 8.76% | 11/12 |
| Right | 0.915 → 0.770 s | 15.86% | 12/12 |
| Dual | 0.982 → 0.774 s | 21.13% | 12/12 |

With the native extension disabled, each four-pair series included a
first load and three hits. All 12 pairs matched.

| Arm | Reload → reuse | Median time saved | Faster pairs |
|---|---:|---:|---:|
| Left | 4.227 → 4.100 s | 2.99% | 4/4 |
| Right | 3.504 → 3.240 s | 7.54% | 4/4 |
| Dual | 3.166 → 2.804 s | 11.41% | 4/4 |

### End-to-end batch time

We also measured six alternating pairs of new Python processes at
`dde264a`. The only change was `--reuse-model`.
Both commands used the native backend and a 128 MiB clean image cache.
Each ran the left, right and dual visible cases with four seeds per
case. The total includes startup, loading, rendering, fitting and writing
the 12 checkpoints. Each reuse process loaded three models and reused
them nine times. All 96 frames were cache misses in each process, so
both versions paid the full rendering cost.

| Median per process | Reload | Reuse |
|---|---:|---:|
| Wall time | 31.56 s | 30.38 s |
| CPU time | 31.55 s | 30.36 s |
| Peak RSS | 507.90 MiB | 495.81 MiB |

Model reuse was faster in all six pairs. Median wall time fell by **3.77%**.
All 144 records matched the corresponding rows in the 56-trial native
run after excluding elapsed times. These repeats measure performance
on existing seeds.

### Process memory

Each peak below comes from a separate Linux process running five consecutive fits.
All processes collected garbage once before the first call. The second
comparison also collected before every call. We kept the five reports
until after measuring peak RSS. Each reuse process had one miss and
four hits.

| Arm | Default GC, reload → reuse | Full GC before each call, reload → reuse |
|---|---:|---:|
| Left | 239.32 → 200.45 MiB | 200.39 → 200.37 MiB |
| Right | 281.91 → 200.73 MiB | 198.67 → 200.17 MiB |
| Dual | 320.82 → 263.04 MiB | 274.20 → 264.09 MiB |

A retained model takes memory between calls. The right arm used slightly
more peak memory with reuse and explicit collection. After releasing the
cache and collecting, no Trimesh objects remained in any of the 12 workers.

## Image cache hits

The next change, `e4d4ee8`, moves the image lookup ahead of world mesh
assembly. The earlier renderer at `dde264a` transformed every vertex and
assembled all the faces before it could recognize a repeated frame.

In a synthetic sequence the local meshes and camera stay fixed. The
renderer hashes the vertices, faces, referenced-vertex masks and camera
pose once per sequence. For each frame it adds the link transforms to
the digest. This distinguishes identical joint values with different
joint origins or fixed positions. Intrinsics and backend are also part
of the key. A public `render_depth` call starts a new sequence so mesh
edits between calls are visible. Hits return independent images. Later
versions store [sparse foreground pixels](BATCHED_CALIBRATION.md#clean-depth-images)
when they meet the size and visibility thresholds.

### Eight repeated frames

Each side of a pair ran in a fresh process. The worker rendered eight
poses with a 128 MiB cache limit, then timed the same poses, including sequence
preparation. The [runner](../scripts/benchmark_render.py) rejects partial
hits. Depth, link IDs, normals and link names matched both the first
render and the saved checksums from main.

| Arm | Eight hits before → after | Speedup | Faster pairs |
|---|---:|---:|---:|
| Left | 91.57 → 7.78 ms | 11.77× | 4/4 |
| Right | 91.43 → 7.62 ms | 12.01× | 4/4 |
| Dual | 139.55 → 11.76 ms | 11.87× | 4/4 |

The table measures hits only. With caching off, the updated renderer was
slightly slower in each initial pair. We followed up with six alternating pairs per arm.
The changes in median time were below 0.4% in either direction.

| Arm | Initial pair | Six more pairs, medians | Change in median time |
|---|---:|---:|---:|
| Left | 1.456 → 1.467 s | 1.440 → 1.441 s | +0.08% |
| Right | 1.454 → 1.473 s | 1.447 → 1.442 s | -0.36% |
| Dual | 2.336 → 2.345 s | 2.323 → 2.326 s | +0.13% |

### Repeated scenes in a complete batch

For a second end-to-end comparison, both versions used model reuse and
a 128 MiB pixel cache. Each fresh process ran five dual-arm cases at
seeds 22002 and 22003. The first two trials rendered 16 frames. The
other eight trials reused those poses with different noise or solver
settings. The comparison includes startup, rendering, ten independent
fits and checkpoint writes.

| Median per process | Before | After |
|---|---:|---:|
| Wall time | 25.670 s | 23.670 s |
| CPU time | 25.655 s | 23.650 s |
| Peak RSS | 361.986 MiB | 369.203 MiB |
| Render time for 16 misses | 5.251 s | 5.135 s |
| Render time for 64 hits | 1.254 s | 0.102 s |

The updated renderer was faster in all six pairs. Median wall time fell
by **7.79%** and median peak RSS increased by **7.22 MiB**. The two
render rows are components of total time. All 120 records matched the
corresponding regression results after excluding numerical source
identity and timings. This workload differs from the 12-trial model
reuse comparison, so the two percentages cannot be combined.

## Regression checks

We tested `e4d4ee8` on three plans covering 360 distinct synthetic trials.
We also reran the 56-trial plan with R-tree search. All four batches matched
both the reference shown and the [previous native results](ICP_SEARCH.md#regression-coverage).
The two current backends also matched each other on the shared plan.
We compared every result and proposal field, excluding only the source
fingerprint and elapsed fit and render times.

| Backend | Plan | Reference | Accepted | Rejected | Reuse hits / misses |
|---|---|---|---:|---:|---:|
| Native | [benchmark_throughput.json](../configs/benchmark_throughput.json) | `3c15945` | 52 | 4 | 47 / 9 |
| R-tree | [benchmark_throughput.json](../configs/benchmark_throughput.json) | `3c15945` | 52 | 4 | 47 / 9 |
| Native | [benchmark_budget_v032.json](../configs/benchmark_budget_v032.json) | `3933a7d` | 56 | 8 | 59 / 5 |
| Native | [benchmark_final.json](../configs/benchmark_final.json) | `3933a7d` | 224 | 16 | 231 / 9 |

Across the 360 trials, the solver accepted 332 fits and rejected 28.
The 56-trial plan used a 128 MiB pixel cache. The other two used 256 MiB.
We merged two shards containing 55 records, checked that a backend change
was rejected before writing, ran only the missing fit and then resumed
again with model reuse off. All 56 checkpoint digests stayed unchanged
on the second resume.

The locked environment passed **228 tests**. The reproduction matched
nine JSON reports against main after excluding timings and the verified
dataset directory. Four NPZ files and the preview PNG matched byte for
byte. The six focused suites passed 71 tests each with Rtree 1.3,
NumPy 2.2, Trimesh 4.4 and Python 3.12 in separate environments. Forcing
R-tree search passed 70 with one native-only test skipped. Six additional
pairs on Python 3.12 matched within that environment. With the native
extension disabled and no Trimesh, Rtree or Embreex installed, six
focused suites passed 49 tests with 14 dependency-related skips.

The 0.1° reference is descriptive. Two accepted stress cases still
exceeded it. Maximum joint error reached 0.13039° at seed 22003 and
0.20102° at seed 18007. These are synthetic comparisons.
They do not establish hardware accuracy.

## Reproduce the comparisons

For this historical study, use a separate checkout at `c7f9e64` with
the [locked environment](../README.md#quick-start) and external assets.
Run `bash scripts/reproduce.sh` there to create the observations. Choose
a free logical CPU and use only trusted revisions. The source checks
below require the earlier extension and runner. See the
[current instructions](BATCHED_CALIBRATION.md#reproduction) to measure
the updated implementation.
The two native revisions have the same C++ source and build settings,
so both sides can use the same binary. The replay commands record the
hash of the library each side actually loaded.
They extract the measured model revision under the output directory
and leave your checkout unchanged. Run all blocks in one Bash shell.

```bash
set -euo pipefail
base=3c159456b2aec0d8df4ccceab75dbb0187ed8d3b
previous=9a6741e2b45ade6a98b96bc2eb28423a9846d8b1
model=dde264a966a5ec6f08663b85cd603978a99ac2bc
git diff --exit-code --quiet "$previous" -- setup.py omnicalib/_bvh.cpp
assets="$(realpath ../HumanoidAssets/Marvin_M6_S_CCS_696_V4.0)"
run="$(mktemp -d "$PWD/outputs/model-XXXXXXXX")"
cpu=5  # Choose an available CPU on this machine.
export PYTHONPATH="$PWD" OMNICALIB_DISABLE_NATIVE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_THREAD_LIMIT=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
runner=(taskset -c "$cpu" nice -n 10 "$PWD/.venv/bin/python")
extension="$("${runner[@]}" -c 'from omnicalib import _bvh; print(_bvh.__file__)')"
"${runner[@]}" -c 'from omnicalib.proximity import triangle_backend; assert triangle_backend()["name"] == "native"'
git diff --exit-code --quiet "$model" -- setup.py omnicalib/_bvh.cpp scripts/benchmark.py
reference="$run/previous"
mkdir "$reference"
git archive "$model" | tar -x -C "$reference"
cp "$extension" "$reference/omnicalib/"
export PYTHONPATH="$reference"
for mode in left right dual; do
  inputs=(--datasets outputs --asset-root "$assets" --mode "$mode")
  "${runner[@]}" "$reference/scripts/benchmark_replay.py" --baseline-ref "$base" \
    "${inputs[@]}" --repeats 6 --output "$run/default_$mode.json"
  OMNICALIB_DISABLE_NATIVE=1 "${runner[@]}" "$reference/scripts/benchmark_replay.py" \
    "${inputs[@]}" --baseline-ref "$base" --repeats 4 \
    --output "$run/default_rtree_$mode.json"
  common=(--baseline-ref "$previous" --baseline-extension "$extension" --reuse-model)
  "${runner[@]}" "$reference/scripts/benchmark_replay.py" "${inputs[@]}" "${common[@]}" \
    --repeats 12 --output "$run/reuse_$mode.json"
  "${runner[@]}" "$reference/scripts/benchmark_lifetime.py" "${inputs[@]}" "${common[@]}" \
    --repeats 5 --output "$run/memory_$mode.json"
  OMNICALIB_DISABLE_NATIVE=1 "${runner[@]}" "$reference/scripts/benchmark_replay.py" \
    "${inputs[@]}" --baseline-ref "$previous" --reuse-model --repeats 4 \
    --output "$run/rtree_reuse_$mode.json"
done
```

### Measure the model reuse flag

Use the same shell to measure whole processes. This example uses GNU time
for elapsed seconds, CPU seconds and peak RSS in KiB. The recorded wall
times use a monotonic clock around the same command.

```bash
"${runner[@]}" - "$run/visible.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path("configs/benchmark_throughput.json").read_text())
plan["cases"] = plan["cases"][:3]
plan["purpose"] = "Visible cases, four seeds, six paired runs to isolate --reuse-model"
Path(sys.argv[1]).write_text(json.dumps(plan, indent=2) + "\n")
PY
for i in {1..6}; do
  order=(fresh reuse)
  if (( i % 2 == 0 )); then order=(reuse fresh); fi
  for option in "${order[@]}"; do
    extra=()
    if [[ $option == reuse ]]; then extra=(--reuse-model); fi
    name="${option}_$i"
    /usr/bin/time -o "$run/$name.metrics" -f '%e %U %S %M' \
      "${runner[@]}" "$reference/scripts/benchmark.py" --plan "$run/visible.json" \
      --asset-root "$assets" --render-cache-mib 128 --output "$run/$name" \
      "${extra[@]}" > "$run/$name.log"
  done
  "${runner[@]}" "$reference/scripts/compare_benchmarks.py" \
    "$run/fresh_$i" "$run/reuse_$i" --output "$run/compare_$i.json"
done
```

### Reproduce the image cache measurements

Keep the same shell variables. The warm comparison needs both revisions
to support the cache. The runner renders the full sequence in each fresh
worker, checks that all eight frames hit on the next pass and verifies the
image bytes. Without `--warm-cache-mib` it renders only once.

```bash
export PYTHONPATH="$PWD"
for mode in left right dual; do
  inputs=(--datasets outputs --asset-root "$assets" --mode "$mode" --baseline-ref "$model")
  "${runner[@]}" scripts/benchmark_render.py "${inputs[@]}" \
    --repeats 4 --warm-cache-mib 128 --output "$run/warm_$mode.json"
  "${runner[@]}" scripts/benchmark_render.py "${inputs[@]}" \
    --repeats 6 --output "$run/uncached_$mode.json"
done
```

For the repeated-scene CLI comparison, each process starts with both
caches empty. Use the same archive and native binary as before.

```bash
"${runner[@]}" - "$run/repeated.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path("configs/benchmark_throughput.json").read_text())
keep = {"dual_visible", "dual_encoder_noise", "dual_scale_outliers",
        "dual_quadratic_axial", "dual_dropout_quantized"}
plan["cases"] = [case for case in plan["cases"] if case["id"] in keep]
plan["seeds"] = [22002, 22003]
plan["purpose"] = "Repeated dual-arm scenes, five cases and two seeds"
Path(sys.argv[1]).write_text(json.dumps(plan, indent=2) + "\n")
PY
for i in {1..6}; do
  order=(previous optimized)
  if (( i % 2 == 0 )); then order=(optimized previous); fi
  for variant in "${order[@]}"; do
    src="$PWD"
    if [[ $variant == previous ]]; then src="$reference"; fi
    name="${variant}_$i"
    PYTHONPATH="$src" /usr/bin/time -o "$run/$name.metrics" -f '%e %U %S %M' \
      "${runner[@]}" "$src/scripts/benchmark.py" --plan "$run/repeated.json" \
      --asset-root "$assets" --render-cache-mib 128 --reuse-model \
      --output "$run/$name" > "$run/$name.log"
  done
  "${runner[@]}" scripts/compare_benchmarks.py \
    "$run/previous_$i" "$run/optimized_$i" --output "$run/pose_compare_$i.json"
done
```

Use the [batch reproduction commands](ICP_SEARCH.md#reproduce-the-measurements)
from the current checkout for the regression checks. Add `--reuse-model`
to the candidate calls to `scripts/benchmark.py`. Use fresh output
directories when changing the numerical revision or search backend.
