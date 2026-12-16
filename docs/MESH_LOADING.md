# Mesh loading and memory during repeated calibration

On 20 consecutive dual-arm fits with fresh models, peak process memory
fell from **433.9 to 233.4 MiB**. The default still loads a new model on
every call. No application-wide garbage collection or cache is required.

We compared `2826b3e` with `11ebc7b` on the same eight-frame synthetic
Marvin observations used for [batched calibration](BATCHED_CALIBRATION.md).
Both revisions used the same native binary, or both used R-tree.
The [measurements](results/mesh_loading.json) include the source and input
hashes, individual timings, per-call memory samples and batch results.

## Where the memory went

Converting a scene to one mesh can copy each instance and then copy the
combined result. The [asset adapter](../omnicalib/assets.py) now transforms
unique instances in place for private, single-part GLB and STL inputs.
It follows scene node order, applies the same transforms and preserves
face order. The public `sample_urdf_surfaces` API still uses the original
loader. Shared instances keep the standard scene conversion. Links with
multiple visual parts keep the standard loader too, since some trimesh
versions retain supplied face normals when joining parts.

The adapter drops temporary cross products after sampling. It releases
vertex and face buffers after a fit, even on a solver error, or when
the retained model is evicted or cleared. A scaled observation needs a
second mesh only when rendering. Points and random draws are unchanged.

Trimesh objects can refer to themselves through helper objects. To check
what those objects held, we disabled automatic collection in two separate
diagnostic processes for three dual-arm fits. After the third fit the old
process had 165 tracked meshes with 233.3 MiB of vertex and face arrays.
The new process had 63 tracked objects with empty arrays. These totals
sum array sizes. The process peaks below were measured separately with
automatic collection enabled.

## Peak resident memory

Each cell gives the peak RSS in MiB of one process per revision, measured
by [benchmark_lifetime.py](../scripts/benchmark_lifetime.py). Workers
start after a full collection and keep the reports until the final
measurement. The last column adds a full collection before each call.
Allocation history affects the peaks.

| Backend and arm | Calls per process | Default collection | Extra collection |
|---|---:|---:|---:|
| Native left | 20 | 284.4 → 179.3 | 201.5 → 180.2 |
| Native right | 20 | 277.3 → 175.1 | 200.1 → 177.5 |
| Native dual | 20 | 433.9 → 233.4 | 276.0 → 232.1 |
| R-tree dual | 8 | 413.0 → 270.3 | 309.1 → 268.9 |

A separate dual-arm comparison used `11ebc7b` on both sides. Over 20
calls, [model reuse](MODEL_REUSE.md) changed the native peak from
235.9 to 232.6 MiB with default collection. In eight alternating timing
pairs it reduced the median from 0.959 to 0.783 s, including the first
load and seven hits. Across the five memory experiments, all 352 reports
matched the reference for the same input after removing timers. No
tracked Trimesh objects remained after final cleanup.

## Time per fit

[Replay](../scripts/benchmark_replay.py) includes loading, sampling, index
construction, fitting and report creation. It excludes pre-call garbage
collection and writing the reports. The table shows median seconds and
the number of faster pairs out of 12, alternating which version ran first.
R-tree combines two blocks of six pairs. We ran on a shared Ryzen 9
9950X with one logical CPU per process. Small timing differences can
depend on other activity.

| Arm | Native | Faster pairs | R-tree | Faster pairs |
|---|---:|---:|---:|---:|
| Left | 1.307 → 1.269 | 8 | 4.006 → 3.919 | 9 |
| Right | 0.930 → 0.910 | 9 | 3.110 → 3.071 | 8 |
| Dual | 0.999 → 0.910 | 12 | 3.284 → 3.264 | 7 |

The dual-arm native median fell 8.9%. The R-tree difference on that
input was only 0.6% and varied by block. The first block went from
3.326 to 3.331 s and the second from 3.162 to 2.972 s.

Isolating model preparation makes the change easier to measure. The
median fell from 123 to 82 ms on the left, 119 to 75 ms on the right
and 191 to 130 ms for both arms. We timed `_load_surfaces` on each
configuration's surface and anchor links with 300 samples per link,
seed 7 and no model cache. After one warm-up per side we ran 16
alternating pairs, with a full collection before each timer. Hashes
of the input identities, geometry and draws matched in every pair.

## Result checks

All 72 timed fresh-model pairs and all eight reuse pairs agreed on
every non-timing field. We compared another 12 pairs within four
alternate environments, covering Python 3.12, NumPy 2.2, SciPy 1.11
and trimesh 4.4. Each used the native index and matched its own baseline.

We reran the [728 synthetic trials](BATCHED_CALIBRATION.md#regression-checks)
with the native index and the 56 throughput trials with R-tree. The
published result digests matched. In the 728 trials the solver accepted
690 fits and rejected 38. Two accepted fits exceeded the 0.1° reference
for maximum joint error. The [sensitivity plan](../configs/benchmark_sensitivity.json)
adds 39 trials, including scaled meshes and perturbed joint origins.
All 39 matched `2826b3e`. Both versions accepted all 39 even though
17 exceeded 0.1°. The largest error was 1.176° with 1 mm joint-origin
noise at seed 29. Solver acceptance alone cannot establish physical
accuracy.

The [batch comparison](../scripts/compare_benchmarks.py) excludes only
`source_sha256`, `result.elapsed_s` and `result.render_seconds`. All
767 distinct trials completed without exceptions or changed data fields.

## Reproduction

Use the [locked environment and saved observations](BATCHED_CALIBRATION.md#reproduction).
The following Bash example reproduces the dual-arm comparison on Linux
from a checkout of `11ebc7b` or the same numerical sources. Select an
available CPU and supply the external Marvin assets. The C++ source is
unchanged, so both sides can load the same locally built extension.

```bash
set -euo pipefail
export PYTHONPATH="$PWD" OMNICALIB_DISABLE_NATIVE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_THREAD_LIMIT=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
runner=(taskset -c 13 nice -n 10 "$PWD/.venv/bin/python")
extension="$("${runner[@]}" -c 'from omnicalib import _bvh; print(_bvh.__file__)')"
run="$(mktemp -d "$PWD/outputs/mesh-XXXXXXXX")"
args=(--baseline-ref 2826b3e8f2d1a66fbc56385ffdfa42365f23c9ea
      --asset-root ../HumanoidAssets/Marvin_M6_S_CCS_696_V4.0
      --datasets "$PWD/outputs" --mode dual)
"${runner[@]}" scripts/benchmark_lifetime.py "${args[@]}" --repeats 20 \
  --baseline-extension "$extension" --output "$run/memory.json"
"${runner[@]}" scripts/benchmark_replay.py "${args[@]}" --repeats 12 \
  --baseline-extension "$extension" --output "$run/replay.json"
OMNICALIB_DISABLE_NATIVE=1 "${runner[@]}" scripts/benchmark_lifetime.py \
  "${args[@]}" --repeats 8 --output "$run/rtree.json"
```

Use `--mode left` or `--mode right` for single arms. For the separate
reuse comparison set `--baseline-ref 11ebc7b` and add `--reuse-model`.
Use 20 calls for memory and eight pairs for time.

For the batch checks use [the published plans and seeds](BATCHED_CALIBRATION.md#full-synthetic-comparison)
with `--order model-seed --reuse-model`. Set `--render-cache-mib 3`
for the point budget plan and `--render-cache-mib 1` elsewhere. The
additional sensitivity run used its default seeds. Verify each batch
with `scripts/audit_results.py --expect-digest` and the corresponding
`results_sha256` under `batches` in the [results file](results/mesh_loading.json).
