# Batched calibration on synthetic Marvin observations

For repeated synthetic views, the biggest saving comes from rendering
each view once. For reaching poses it comes from batching evaluations
inside inverse kinematics. A saved observation requires neither step.
The measurements below separate all three workloads.

- [Replay](#saved-observation-replay) compares full fits of the same saved frames.
- [Reaching](#reaching-poses) measures pose generation and the whole command separately.
- [Image storage](#clean-depth-images) and [scheduling](#scheduling-repeated-views)
  measure independent controls on cache hits.
- [Regression checks](#regression-checks) cover **728 distinct trials**,
  including 688 from five plans and [40 with extra seeds](#two-additional-seeds).
  The [results file](results/batched_calibration.json) gives individual
  timings, hashes, environments, acceptance counts and memory readings.
  [Reproduction](#reproduction) lists the commands.

We used one logical CPU (13) on a shared AMD Ryzen 9 9950X workstation
with Linux x86-64. The primary environment used Python 3.10.0,
NumPy 1.26.4, SciPy 1.15.3 and the [locked packages](../requirements-lock.txt).
OpenMP, BLAS, NumExpr and Rayon were set to one thread. We alternated
which version ran first for paired timings. Each speedup divides the
two medians from the same experiment. Machine load varies across
experiments.

**Main** refers to `3c15945`, **previous** to `c7f9e64` and **current**
to the numerical code at `213ea82`. Later changes to the benchmark
runner, comparison and audit leave this numerical fingerprint unchanged.
The previous revision already has a native triangle index and both
optional caches. All inputs are synthetic. Acceptance by the solver
does not establish accuracy on a physical robot.

## Saved observation replay

The [replay runner](../scripts/benchmark_replay.py) times a complete
`calibrate_dataset` call with the robust profile on eight frames.
It includes model loading, index creation, fitting and report construction.
It excludes rendering, saving the report and a full garbage collection
before each call. Automatic collection stays on. The first two tables
use a fresh model per call.

### Relative to main

Main uses R-tree. For each arm we measured six alternating pairs with
the current native backend and four with R-tree on both sides. Each
column has its own main timings.

| Arm | Main → current native | Speedup | Main → current R-tree | Speedup |
|---|---:|---:|---:|---:|
| Left | 23.666 → 1.055 s | 22.43× | 23.553 → 3.634 s | 6.48× |
| Right | 16.038 → 0.740 s | 21.67× | 16.218 → 2.827 s | 5.74× |
| Dual | 12.709 → 0.801 s | 15.87× | 12.811 → 2.816 s | 4.55× |

### Relative to the previous implementation

Each comparison uses the same backend on both sides. The R-tree results
pool three blocks of six pairs each, including the first noisy left-arm
block in which only four of six pairs were faster.

| Arm | Native | Time saved | Faster pairs | R-tree | Time saved | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| Left | 1.222 → 1.048 s | 14.3% | 8/8 | 3.988 → 3.636 s | 8.8% | 16/18 |
| Right | 0.845 → 0.738 s | 12.6% | 8/8 | 3.368 → 2.918 s | 13.4% | 18/18 |
| Dual | 0.892 → 0.791 s | 11.4% | 8/8 | 3.037 → 2.838 s | 6.5% | 18/18 |

On Python 3.12 with NumPy 2.5.5 and SciPy 1.18.1, another four native
pairs per arm reduced medians by 14.6–17.5%. All 12 were faster.

### Repeated fits

The same current binary and sources ran on both sides. Only the second
side used [model reuse](MODEL_REUSE.md). Each series counts the first
load and seven hits. A retained model consumes additional memory until
the cache is released.

| Arm | Fresh → reused | Time saved | Faster pairs |
|---|---:|---:|---:|
| Left | 1.059 → 0.934 s | 11.7% | 8/8 |
| Right | 0.736 → 0.608 s | 17.3% | 8/8 |
| Dual | 0.776 → 0.573 s | 26.2% | 8/8 |

Across all 144 pairs, every field except timing matched within each
pair. The normalized report hashes also matched across the Python 3.10
series, including both triangle backends and the reuse comparison.

### Replay memory

The figures in this section precede the [mesh loading update](MESH_LOADING.md).
That follow-up compares `2826b3e` and `11ebc7b` over 20 fresh loads per arm.

The [memory runner](../scripts/benchmark_lifetime.py) starts separate
processes for each configuration. Each calls the solver five times.
These are the observed **process peaks in MiB** with automatic garbage
collection. Each cell shows a single pair of processes. The first two
columns compare previous and current code with fresh models. The last
uses the same current native implementation on both sides and changes
only model retention.

| Arm | Native | R-tree | Current native, fresh → reused |
|---|---:|---:|---:|
| Left | 239.1 → 235.8 | 269.5 → 282.5 | 236.1 → 198.8 |
| Right | 280.9 → 279.3 | 268.9 → 270.6 | 279.0 → 197.4 |
| Dual | 322.7 → 345.7 | 391.0 → 379.9 | 356.7 → 255.6 |

Another set of workers forced a full collection before each call. The
[results file](results/batched_calibration.json) includes both sets and
resident memory after each fit. No tracked Trimesh instance remained
after releasing caches and collecting in any of the 36 workers. The
allocator can retain memory after objects are released. These peaks
depend on allocation history and do not set a memory limit.

The dual-arm native peak increased in the five-call test with fresh
models. We followed up with **20 calls per process** on the same
observations. Peak RSS was 407.3 → 419.3 MiB with default collection
and 277.7 → 276.6 MiB with a full collection before every call. All
80 reports matched the five-call results after removing the timers.
All four processes released their tracked meshes on cleanup.

## Reaching poses

The [final plan](../configs/benchmark_final.json) includes a
`dual_onboard_reaching` case for seeds 12001–12020. We compared the
previous implementation at `c7f9e64` with `213ea82`. Each seed runs once
per version, reversing the order on every other seed. The two experiments
below measure different parts of the same workload.

| Median per seed | Previous | Current | Speedup | Faster pairs |
|---|---:|---:|---:|---:|
| Fitting and held-out pose draws | 8.401 s | 0.667 s | 12.59× | 20/20 |
| Complete command, including both draws | 11.926 s | 4.183 s | 2.85× | 20/20 |

The first measurement times two calls to `sample_reaching_poses` with
the model already loaded. The 360 joint vectors matched byte for byte.
For 12 of the seeds we also recorded all 242 attempts, including 26
that reached the evaluation limit. The status codes, final joint states,
residuals, Jacobians and evaluation counts matched. The solver reported
23,568 function evaluations and 19,117 Jacobian evaluations across those
attempts. The speedup comes from evaluating multiple states together.

For the second measurement, keep only `dual_onboard_reaching` in a copy
of the final plan. Run [benchmark.py](../scripts/benchmark.py) in a
fresh process per version and seed with `--seeds` set to that one seed,
a new output directory and both caches off. Time the entire command,
including interpreter startup, loading the model, both draws, rendering
eight frames, fitting and writing the reports. All 40 records matched
the corresponding regression records. Median peak RSS fell from 325.9
to 318.6 MiB.

## Clean depth images

Use `--render-cache-mib` for repeated synthetic views. It defaults to zero.
The [renderer](../omnicalib/render.py) can retain only foreground depth,
link IDs, normals and flat pixel indices for images of at least 256 pixels
when the foreground covers 1 pixel to 25% of the image. It keeps
small, empty and denser views whole when they fit. Each hit restores
independent arrays with the original background bytes. Noise, sampling
and fitting still run for each trial. The budget counts retained arrays,
including indices. Meshes, temporary arrays and cache bookkeeping need
additional memory.

For 24 saved frames, the retained arrays fell from **16,588,800 to
1,453,584 bytes** (91.2% less). The measured clean images and link names
matched main. Two further reads matched after previously returned images
were mutated.

### A batch with an 8 MiB image budget

We isolated this change by comparing `c7d36ca` and `a10b258`. In a copy
of the [throughput plan](../configs/benchmark_throughput.json), we kept
only `dual_visible`, `dual_encoder_noise` and `dual_scale_outliers` in
that order, with seeds 22001 through 22004. Both versions used the native
backend, `--reuse-model` and `--render-cache-mib 8`. The six alternating
process pairs include startup, model loading, rendering, independent
fits and checkpoint writes.

| Per process | Whole images | Sparse storage enabled |
|---|---:|---:|
| New frames / hits | 96 / 0 | 32 / 64 |
| Retained bytes at exit | 8,294,400 | 2,167,792 |
| Median elapsed time | 52.627 s | 32.539 s |
| Median peak RSS | 367.5 MiB | 375.8 MiB |

The median fell **38.2%** because the cache could hold all 32 distinct
images. Median peak process memory **increased by 8.3 MiB**. The image
budget does not cap process memory. All 72 paired trial records matched
after removing the numerical source fingerprint and the two timers.

We repeated this comparison with **128 MiB**, enough for both versions
to keep every view. Both recorded 64 hits and 32 misses. Median elapsed
time was 27.187 s for whole images and 27.278 s for sparse images.
Each version was faster in two of four pairs. The sparse cache retained
2,167,792 bytes compared with 22,118,400 bytes for whole images. Median peak RSS
fell from 378.9 to 373.2 MiB. All 96 trial records matched their
corresponding regression cases. The throughput benefit at 8 MiB depends
on avoiding additional renders.

### Time per sequence of eight frames

[Each worker](../scripts/benchmark_render.py) loads one recorded sequence.
The timer covers the renderer, including sequence setup for the hits.
The uncached comparisons use three pairs against main and four against
the previous implementation. For the last column, four process pairs
each primed a 128 MiB cache before timing all eight hits.

| Arm | Main → current, uncached | Previous → current, uncached | Previous → current, hits |
|---|---:|---:|---:|
| Left | 2.266 → 1.493 s | 1.461 → 1.463 s | 7.73 → 7.77 ms |
| Right | 2.237 → 1.473 s | 1.464 → 1.461 s | 7.74 → 7.81 ms |
| Dual | 3.745 → 2.391 s | 2.400 → 2.390 s | 11.99 → 12.10 ms |

All images matched, including depth, labels, surface normals and link
names. Compared with the previous version, the uncached medians changed
by 0.40% or less. A sparse hit reconstructs the full image. The eight
hits together took 0.04–0.10 ms longer at the median.

## Scheduling repeated views

The default `--order plan` runs all seeds of a case before starting
another case. With a small cache this can evict the first view before a
different noise model requests it. Use the following command on a fresh
output directory to keep related trials together.

```bash
.venv/bin/python scripts/benchmark.py \
  --plan configs/benchmark_throughput.json --output outputs/grouped_throughput \
  --order model-seed --reuse-model --render-cache-mib 1
```

The [runner](../scripts/benchmark.py) groups cases by configuration and
anchor setting in order of first appearance. Within each group it visits
seeds in the requested order and groups cases by posture mode. It never
uses these hints to decide whether to return a cached model or image.
Each cache still verifies the inputs. The output keeps the plan's case
order and each case's seed order. A single-case plan has the same order
under both options.

### Full command with 1 MiB

We used four alternating process pairs on the 56-trial throughput plan
at `565993f`. Both sides used the same native extension and model reuse.
Each process started with empty caches. Wall time includes startup,
model verification, rendering, fitting and checkpoint writes.

| Median per process | Plan order | Grouped by model and seed |
|---|---:|---:|
| Wall time | 140.33 s | 76.17 s |
| Time in the renderer | 93.28 s | 30.09 s |
| Peak RSS | 455.9 MiB | 407.8 MiB |
| Image hits / misses | 0 / 368 | 224 / 144 |
| Model hits / misses | 47 / 9 | 50 / 6 |

Grouping reduced median elapsed time by **45.7%** (4/4 pairs faster).
The image cache handled all 224 repeat requests. All 448 records
matched their corresponding regression records. The eight audits
produced identical files.

We also compared both schedules with **128 MiB**. Both stored all
144 views and served 224 hits. Plan order took 75.98 s
and grouping took 75.03 s, a saving of 1.25%. Grouped execution was faster
in 4/4 pairs. Median peak RSS was 427.3 MiB in plan order
and 429.8 MiB with grouping. All 448 records matched.
At both image budgets, grouping reduced model loads from
9 to 6. The large speedup at 1 MiB occurred when grouping
also avoided repeated renders.

### Sizing the image cache

We simulated least-recently-used eviction on the five recorded plans
to find the smallest **whole MiB** budget that kept every repeated view
until its next use. The simulation grouped views by scene, pose sequence,
seed and frame and used the actual visible pixel counts. It modeled
36 bytes per whole pixel and 44 bytes per retained foreground pixel,
including an eight-byte index.

| Plan | Frame requests | Distinct images | Plan order | Grouped | Measured grouped hits at the listed budget |
|---|---:|---:|---:|---:|---:|
| Throughput | 368 | 144 | 7 MiB | 1 MiB | 224 |
| Budget | 512 | 256 | 6 MiB | 1 MiB | 256 |
| Final | 3,200 | 960 | 58 MiB | 1 MiB | 2,240 |
| Point budget | 384 | 64 | 17 MiB | 3 MiB | 320 |
| Frame selection | 1,440 | 240 | 8 MiB | 1 MiB | 1,200 |

The two budget columns are predictions. We checked the grouped budgets
with the native throughput run, the R-tree budget and final runs, and
both backends on the point and selection plans. Only the throughput
experiment also measured plan order at 1 MiB. The 320×240 point budget
plan needs more room than the four 160×120 plans. Different cameras,
postures or scene geometry can change the working set.
The runner prints both cache counts and final retained bytes on exit.

With the previous implementation in plan order at 256 MiB, the point
budget and selection plans ended with 168.75 and 158.20 MiB of images
in their caches. With sparse images, grouping and the listed budgets,
they ended with **2.98 and 0.96 MiB**, respectively. Both kept the same
hit counts. These are retained arrays at exit. They exclude transient
allocations and the rest of the process.

### Resume, merge and recompute

A run can resume with a different order or cache budget. Both caches start
empty. The `run_orders` manifest field lists the schedules used across
resumes and merges. Older manifests imply `plan`. Use a new directory
after changing numerical code, the triangle backend or the binary.

The runner rejects duplicate case IDs or repeated seeds before fitting.
Offline summaries reduce compact samples in manifest order, including
failures. The [merge command](../scripts/merge_benchmarks.py) uses the
sorted seed union in its new manifest. Duplicate checkpoints across
shards retain the usual first-copy policy for matching settings.
`--summarize-only` rejects repeated or unknown case and seed pairs
for the selected source before overwriting the summary.

Before this fix, reading the same 400 saved records in filesystem
order changed the last bits of 95 statistical fields on this machine.
Recomputing the ten complete summaries now reproduced their exact bytes,
including the statistics on elapsed time. Reversing two interleaved seed
shards of the 400-trial native batch and the 64-trial R-tree batch
also reproduced the original group statistics and audit files.

We also combined four disjoint seed shards from recorded 56-trial runs
with different schedules and budgets. Forward and reverse merge order
gave identical statistics including elapsed times. Four resumes using
both schedules reused all 56 checkpoints and kept every file in `runs/`
unchanged.

## How the changes preserve the fit

### Bounded inverse kinematics

The dual-arm reaching case draws eight poses for fitting and ten more
for evaluating the calibrated model. Each draw may need several attempts.
[The sampler](../omnicalib/motion.py) evaluates a batch of three-point
finite differences in the original joint order. It uses a centered
difference when possible. At joint limits it can step twice in one
direction or shorten the centered step. Both paths divide by the distance
between the actual floating-point endpoints. The target, regularizer,
random stream, bounds, evaluation budget and success criteria stay fixed.

[Forward kinematics](../omnicalib/kinematics.py) follows the original tree
order for every state. It keeps unselected joint values, per-frame fixed
positions and mimic drivers, including drivers on branches outside the
requested link paths. Built-in models with a supported axis type can use
the batch path. Custom models retain their own FK methods. IK and
double-support FK use the scalar path above 32,768 simultaneous link
transforms. The [wrist solver](../omnicalib/upper.py) processes at most
4,096 motion pairs at once. [Double-support](../omnicalib/lower.py)
callbacks receive independent, writable transforms for every link.

### ICP

- A fit retains poses and spatial Jacobians for **one** joint offset
  vector. Matching, whitening and residual evaluation can share them.
  The solver streams frames if it estimates that their transform and
  Jacobian arrays would exceed 8 MiB. This estimate excludes temporary
  arrays, Python objects and the separate triangle candidate cache.
- Numerical perturbations skip the analytic Jacobian. Requests for
  whitening or diagnostics can still compute it at the same offsets.
  The camera Jacobian evaluates both ends of all six perturbations in a
  single batch, subtracting the relative poses before applying the
  nominal transform.
- Camera initialization limits the search to points that could match
  an anchor. Every link still competes for those points. A retry projects
  only unresolved points at the original distance gate. A singleton from
  a larger batch uses the same matrix multiplication path as its parent.
- Native traversal processes leaves of up to 32 faces. It checks all
  six inclusive box boundaries using SSE2
  where available, with a portable C++11 implementation elsewhere. The
  [R-tree path](../omnicalib/proximity.py) can refresh part of a cached
  neighborhood. It uses observation indices and verifies that the saved
  box contains the complete current box. It then clips the merged face
  lists to the current bounds. The 8 MiB candidate allowance includes
  row indices. A batch that will not fit falls back to streaming.
- Trimming selects the two neighboring distances with a partition and
  interpolates from the nearer endpoint. The original grouping, small
  group exemptions, tie handling and observation order are retained.

See [the search description](ICP_SEARCH.md) for candidate bounds, tie
rules and how to select the R-tree backend.

### Isolated checks

These measurements compare one change at a time. They overlap with the
full fits, so the speedups cannot be multiplied together.

| Workload | Revisions | Pairs | Median before → after |
|---|---|---:|---:|
| Wrist, 18 motion pairs | `fa4773e` → `68593a0` | 8 | 53.04 → 6.64 ms |
| Wrist, 96 motion pairs | Same | 8 | 223.08 → 8.72 ms |
| Four stances, gravity and priors | Same | 6 | 139.61 → 52.91 ms |
| Same with 0.001° encoder noise | Same | 6 | 131.83 → 45.01 ms |
| Dual-arm outlier fits with warm caches | `a10b258` → `fa4773e` | 8 | 3.468 → 3.328 s |

For the synthetic wrist and stance cases we checked the least-squares
evaluations, residuals, final Jacobians and diagnostics of both versions.
All 18 wrist and eight stance fixtures matched within each of four
NumPy/SciPy environments. The [results file](results/batched_calibration.json)
also includes the control with repeated stances, partial R-tree updates
and the test with numerical ICP derivatives. The analytic control was
faster in only three of six pairs.

We captured 3,943 native projection calls on the saved observations.
Replaying them in six rounds against the previous extension reduced median
query time by 19–22% across the three datasets. A portable build with
SSE2 disabled in the traversal also returned identical arrays. Both builds
ran on x86-64.

The [standalone query test](../scripts/benchmark_proximity.py) used
320 or 1,280 faces and 2,000 or 10,000 points. Across the three workloads,
the median fell by 8.6–10.7% for unrestricted queries and 27.9–31.7%
with a 20 mm gate. All 48 pairs were faster. In two fresh processes
the unrestricted query on 100,000 points produced identical bytes and
used 85.0 MiB peak RSS on both sides, rounded to 0.1 MiB.

## Regression checks

Each native trial matched the previous implementation. Repeating the same
trials on R-tree also matched native. We compared every checkpoint field
except the numerical source digest, `result.elapsed_s` and
`result.render_seconds`. We also hashed the normalized records using
sorted JSON keys. The comparisons cover iteration histories, covariance,
asset digests, acceptance decisions and reported errors. They use no
numeric tolerance. The audits check source and asset provenance separately.

| Plan | Cases × seeds | Matched per backend | Accepted | Rejected | Largest accepted joint error |
|---|---:|---:|---:|---:|---:|
| [Final](../configs/benchmark_final.json) | 20 × 20 | 400 | 376 | 24 | 0.09115° |
| [Throughput](../configs/benchmark_throughput.json) | 14 × 4 | 56 | 52 | 4 | 0.13039° |
| [Budget](../configs/benchmark_budget_v032.json) | 8 × 8 | 64 | 56 | 8 | 0.20102° |
| [Point budget](../configs/benchmark_round2_point_budget.json) | 6 × 8 | 48 | 48 | 0 | 0.07183° |
| [Frame selection](../configs/benchmark_round2_selection.json) | 12 × 10 | 120 | 120 | 0 | 0.06044° |
| **Total** | | **688** | **652** | **36** | **0.20102°** |

Of the 36 rejections, 32 were rank deficient, three failed to converge
and one had residuals inconsistent with the modeled noise. No trial
raised an exception. Two accepted `dual_quadratic_axial` trials exceeded
the 0.1° reference, at seeds 22003 and 18007. Both had the same decisions
and errors before these changes. The reference uses synthetic ground
truth unavailable to the estimator.

The two extra plans exercise changes in row selection and observation
density. Point budget varies the limit between 500, 2,000 and 8,000
points per frame, with and without shared encoder covariance. Frame
selection uses the first frames, a random sample or an information
criterion to keep four or six of twelve.

All batches used model reuse. The previous runs used plan order and
128 MiB for throughput or 256 MiB for the other plans. Native used
those settings on the first three plans. R-tree used the same settings
for throughput and grouping with 1 MiB for budget and final. On both
backends, point budget and frame selection ran grouped at 3 and 1 MiB,
respectively. Only the separate 56-trial paired experiment varies the
schedule alone.

### Earlier versions

The 56 throughput trials match main. The 64 budget trials and the
archived 12-seed subset of 240 final trials match `3933a7d` (v0.3.2).
The other eight seeds of the previous final batch were run from the
same frozen numerical sources as the first twelve.

All 48 point budget trials and 120 frame selection trials also match
the v0.3.0 archives. Of the final plan, **393/400** match at current
defaults. The same seven differed before this round. Four changed only
in initialization details and three followed different fit trajectories.
Two of those three, `dual_scale_outliers` seeds 12005 and 12014,
changed from nonconverged to accepted. All seven matched the archive
when rerun with `solver_options.local_continuation` set to `false`,
excluding that setting and the usual provenance and timing fields. See the
[continuation study](CONTINUATION_v031.md).

### Two additional seeds

We also ran all 20 final-plan cases with `--seeds 12022 12021`. These
40 trials are separate from the 688 above. The previous native build ran
in plan order with 256 MiB. Both current backends used grouping with
1 MiB. All three reused models. The 40 records matched across all
implementations under the same exclusions. The solver accepted
38 and rejected 2. Both rejected `left_unanchored` cases were
rank deficient. The largest accepted joint error was
0.09883° for `dual_quadratic_axial` at seed 12022.
Across all 728 trials, the solver accepted 690 and rejected 38 with
no exceptions.

On each current backend we resumed in ascending seed order and then
restored the original order. Each resume reused every checkpoint and
kept its bytes intact. Recomputing each of the three summaries offline
reproduced the saved file exactly. Changing the seed order changed the
[batch digest](#verify-a-single-batch) even though the trial files stayed
the same. Restoring the seed order recovered the original digest.
See `additional_seeds` in the [results file](results/batched_calibration.json)
for both values.

### Regression tooling

The [comparison script](../scripts/compare_benchmarks.py) reads records
in case and seed order. At the depth of the last excluded field it
checks nested values before building paths. It compares JSON types
explicitly, including in the plan, seeds and environment. A changed
subtree still yields the same ordered list of differences.

| Pair of 400-trial batches | Alternating pairs | Before | After | Changed fields |
|---|---:|---:|---:|---:|
| Previous and current solver | 8 | 0.456 s | 0.350 s | 0 |
| v0.3.0 archive and current solver | 4 | 0.451 s | 0.348 s | 3,540 |

Each process timed `compare_batches` after import, including parsing and
validation. We compared `213ea82` and `978219a`. All 12 comparisons
returned the same reports. Peak RSS medians were unchanged within each
series. Generated tests on Python 3.10 and 3.12 each checked 15,400
pairs of nested values, including changes involving `true`, `1` and `1.0`.

Since `be0fbb0` the [audit](../scripts/audit_results.py) shares the strict
JSON reader and runs its checks with or without Python's `-O` flag.
On isolated copies of a real checkpoint, the previous audit passed a
duplicate decision field, an overflowing exponent, and a mismatched
source digest with `-O`. The updated audit rejected all three and kept
the previous report intact.

We independently decoded all 2,064 original records from the five plans
on the previous native, current native and current R-tree paths. The
normalized digests agreed. We also ran all ten current batch audits with
`-O` and obtained byte-identical reports.

### Verify a single batch

To check the [grouped throughput command](#scheduling-repeated-views)
against these measurements, run the audit below. This avoids recomputing
the baseline. Use the same plan, seeds, environment, thread settings
and asset contents. The digest uses exact numbers. A different math
library or CPU can change the last bits of a result. The audit verifies
the snapshot, files and internal consistency before writing the report.
A disagreement leaves any prior report intact.

```bash
.venv/bin/python scripts/audit_results.py outputs/grouped_throughput \
  --expect-digest c28d8b4078ec63be0f1b3b878bca21f859c0e6072d6b7fd2673d438836651cea
```

For other plans, use the corresponding `results_sha256` in
[`regression.plans`](results/batched_calibration.json). Use `--digest` to
compute one for a new complete batch. Both options require all trials to
finish without exceptions. Fits rejected by the solver are included.
To verify an existing batch after moving the original assets, also pass
`--asset-root` with their new root directory.

The audit hashes each record with its URDF and mesh paths relative to
the recorded asset root for that configuration. Paths below the root,
asset hashes and all solver fields remain in the comparison. It omits
only the source fingerprint and the two timers listed above. It then
hashes an object with `plan`, `seeds`, `environment` and `trials`, the
last a sorted list of the record hashes. Both steps use SHA-256 on
compact JSON with sorted keys and ASCII escapes. The separate
`records_sha256` fields preserve the original absolute paths for local
checks. For field-level differences between two local batches use the
[comparison script](../scripts/compare_benchmarks.py).

We verified the audit at `e834a83` on all 15 combinations
of plan and implementation. Changing the asset prefix, filenames and
timings of all 56 throughput records together preserved this digest.
Changing a joint error to the next representable number, editing the
plan or changing a URDF each failed the check.

### Additional checks

The locked test suite passed **273 tests**. A full run of
[reproduce.sh](../scripts/reproduce.sh) with identical numerical code
also regenerated nine reports, four NPZ datasets and a depth preview.
All dataset archives and the PNG matched main byte for byte. The reports
matched after removing the timers and verifying the input directory
change in the saved left-arm replay.

Focused checks at `213ea82` exercised compatible environments separately.

| Environment | Passed | Skipped |
|---|---:|---:|
| Python 3.10, NumPy 2.2.6 | 160 | 0 |
| Python 3.12, NumPy 2.5.5, SciPy 1.18.1 | 160 | 0 |
| SciPy 1.11.4 | 68 | 0 |
| Rtree 1.3.0 | 92 | 0 |
| Trimesh 4.4.0 | 92 | 0 |
| Forced R-tree | 146 | 14 |
| Without mesh packages | 72 | 13 |

The portable C++ build and a separate AddressSanitizer and
UndefinedBehaviorSanitizer build each passed 55 focused checks. Each
also matched projection results on 216 generated meshes with 30,456
rows, both with and without a distance gate. Leak detection was off.

A partial merge of 55 throughput records rejected a resume with the
wrong backend before writing any file. Resuming with grouping fitted
only the missing case. Another resume in plan order reused all 56.
The checkpoints, comparison and audit passed.

## Reproduction

Run from this repository with the [locked environment](../README.md#quick-start),
the external Marvin assets and a Git checkout containing the measured
revisions. Only use trusted revisions and binaries. Run
`bash scripts/reproduce.sh` once to generate the three saved observations.
The commands below use Bash on Linux. Choose an available logical CPU
and run each comparison separately.

### Run the sampler

The [reaching runner](../scripts/benchmark_reaching.py) needs the URDF
and configuration. It does not load meshes, render images or fit the
calibration. It checks that the plan and configuration agree with the
baseline and records hashes of both pose draws together for every seed.

```bash
set -euo pipefail
base=3c159456b2aec0d8df4ccceab75dbb0187ed8d3b
prior=c7f9e6463520bead571f375e9db1c3092930052f
current=213ea82d14d4a3e874ca54e5176b94692c5e7b45
assets="$(realpath ../HumanoidAssets/Marvin_M6_S_CCS_696_V4.0)"
mkdir -p outputs
run="$(mktemp -d "$PWD/outputs/batched-XXXXXXXX")"
cpu=13
py="$PWD/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_THREAD_LIMIT=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD" OMNICALIB_DISABLE_NATIVE=0
runner=(taskset -c "$cpu" nice -n 10 "$py")
"${runner[@]}" scripts/benchmark_reaching.py --baseline-ref "$prior" \
  --asset-root "$assets" --output "$run/reaching.json"
```

### Saved observations

The previous extension and the current one have different source hashes.
Build the previous revision separately. A Git archive alone selects the
R-tree backend. The replay reports include the backend actually loaded
on each side. The reuse command alone keeps a model between calls.

```bash
mkdir "$run/previous"
git archive "$prior" | tar -x -C "$run/previous"
UV_CONCURRENT_BUILDS=1 taskset -c "$cpu" nice -n 10 uv pip install \
  --python "$py" --no-deps --target "$run/build" "$run/previous"
extension=("$run/build"/omnicalib/_bvh*.so)
[[ ${#extension[@]} -eq 1 && -f "${extension[0]}" ]]
cp "${extension[0]}" "$run/previous/omnicalib/"
"${runner[@]}" -c 'from omnicalib.proximity import triangle_backend; assert triangle_backend()["name"] == "native"'

current_ext="$("${runner[@]}" -c 'from omnicalib import _bvh; print(_bvh.__file__)')"
"${runner[@]}" scripts/benchmark_proximity.py --baseline-ref "$prior" \
  --baseline-extension "${extension[0]}" --repeats 8 --memory-points 100000 \
  --output "$run/query.json"
for mode in left right dual; do
  args=(--mode "$mode" --datasets "$PWD/outputs" --asset-root "$assets")
  replay=("${runner[@]}" scripts/benchmark_replay.py "${args[@]}")
  "${replay[@]}" --baseline-ref "$base" --repeats 6 --output "$run/main_$mode.json"
  OMNICALIB_DISABLE_NATIVE=1 "${replay[@]}" --baseline-ref "$base" \
    --repeats 4 --output "$run/main_rtree_$mode.json"
  "${replay[@]}" --baseline-ref "$prior" --baseline-extension "${extension[0]}" \
    --repeats 8 --output "$run/prior_$mode.json"
  "${replay[@]}" --baseline-ref "$current" --baseline-extension "$current_ext" \
    --repeats 8 --reuse-model --output "$run/reuse_$mode.json"
  for block in 1 2 3; do
    OMNICALIB_DISABLE_NATIVE=1 "${replay[@]}" --baseline-ref "$prior" \
      --repeats 6 --output "$run/prior_rtree_${block}_$mode.json"
  done
done
```

Use [benchmark_render.py](../scripts/benchmark_render.py) with the same
`--mode`, `--datasets` and `--asset-root`. Add `--baseline-ref "$prior"
--warm-cache-mib 128 --repeats 4` for hits. For uncached frames, use
`--baseline-ref "$base" --repeats 3` or `--baseline-ref "$prior" --repeats 4`.
Supply a separate `--output` for each.
For isolated memory workers use
[benchmark_lifetime.py](../scripts/benchmark_lifetime.py) with
`--baseline-ref "$prior" --baseline-extension "${extension[0]}" --repeats 5`.
For the longer dual-arm measurement, use `--mode dual --repeats 20`
with that previous extension and no model reuse.
For R-tree, omit the extension and force the backend on both sides.
For the model retention comparison, use `--baseline-ref "$current"
--baseline-extension "$current_ext" --repeats 5 --reuse-model`.

### Full synthetic comparison

The plans supply their own seed lists. Each run needs a fresh output
directory. These commands include all fits and retries, so allow more
time for them than for replay.

```bash
plans=(benchmark_throughput benchmark_budget_v032 benchmark_final
       benchmark_round2_point_budget benchmark_round2_selection)
for plan in "${plans[@]}"; do
  for version in previous native rtree; do
    root="$PWD"
    schedule=()
    budget=256
    if [[ "$plan" == benchmark_throughput ]]; then budget=128; fi
    if [[ "$version" == rtree && "$plan" != benchmark_throughput ]]; then
      schedule=(--order model-seed)
      budget=1
    fi
    disable=0
    if [[ "$version" == previous ]]; then root="$run/previous"; fi
    if [[ "$version" == rtree ]]; then disable=1; fi
    if [[ "$version" != previous && "$plan" == benchmark_round2_* ]]; then
      schedule=(--order model-seed)
      budget=1
      if [[ "$plan" == benchmark_round2_point_budget ]]; then budget=3; fi
    fi
    dest="$run/${plan}_$version"
    (
      cd "$root"
      export PYTHONPATH="$root" OMNICALIB_DISABLE_NATIVE="$disable"
      "${runner[@]}" scripts/benchmark.py --plan "configs/$plan.json" \
        --asset-root "$assets" --render-cache-mib "$budget" --reuse-model "${schedule[@]}" --output "$dest"
    )
    "${runner[@]}" scripts/audit_results.py "$dest" --output "$dest/audit.json"
  done
  for version in previous rtree; do
    "${runner[@]}" scripts/compare_benchmarks.py "$run/${plan}_$version" \
      "$run/${plan}_native" --output "$run/${plan}_${version}_comparison.json"
  done
done
```

The audit checks each frozen snapshot separately. A previous revision
can pass while `working_source_matches_snapshot` is false in the current
checkout. The comparison rejects mismatched plans, environment records,
seed lists, duplicate keys, non-finite numbers and missing records.

### Compare execution orders

For one pair, run this block with the same setup as above. We used
four fresh pairs at 1 MiB and another four with `--render-cache-mib 128`.
At each capacity we reversed the two orders on pairs two and four.
The wall timer surrounds the whole child process.

```bash
pair="$(mktemp -d "$run/order-XXXXXXXX")"
for order in plan model-seed; do
  /usr/bin/time -f '%e %U %S %M' -o "$pair/$order.metrics" \
    "${runner[@]}" scripts/benchmark.py --plan configs/benchmark_throughput.json \
    --asset-root "$assets" --reuse-model --render-cache-mib 1 \
    --order "$order" --output "$pair/$order"
  "${runner[@]}" scripts/audit_results.py "$pair/$order" --output "$pair/$order.audit.json"
done
"${runner[@]}" scripts/compare_benchmarks.py "$pair/plan" "$pair/model-seed" \
  --output "$pair/comparison.json"
```
