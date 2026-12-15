#!/usr/bin/env python3
"""Time the synthetic dual-arm reaching sampler against a trusted Git revision."""

import argparse
import gc
import hashlib
import importlib
import json
import os
import subprocess
import time
from pathlib import Path
from statistics import median

import numpy as np

from omnicalib import assets, motion
from omnicalib.reporting import environment_versions, file_sha256, source_fingerprint, write_json

if __package__:
    from .benchmark_proximity import baseline_module
else:
    from benchmark_proximity import baseline_module


def _measure(samplers, targets, seeds, frame_count):
    """Alternate the order across seeds. Include retries and both independent draws."""
    pairs = []
    for i, seed in enumerate(seeds):
        checksums = {}
        elapsed = {}
        for name in reversed(samplers) if i % 2 else samplers:
            sample, robot = samplers[name]
            gc.collect()
            start = time.perf_counter()
            fitted = sample(robot, targets, frame_count, seed=seed + 40009)
            held_out = sample(robot, targets, 10, seed=seed + 40013)
            elapsed[name] = time.perf_counter() - start
            digest = hashlib.sha256()
            for poses, count in ((fitted, frame_count), (held_out, 10)):
                if (
                    poses.shape != (count, len(robot.active_names))
                    or poses.dtype != np.float64
                    or not np.isfinite(poses).all()
                ):
                    raise ValueError(f"Invalid {name} reaching poses at seed {seed}")
                digest.update(poses.tobytes())
            checksums[name] = digest.hexdigest()
        if checksums["baseline"] != checksums["optimized"]:
            raise ValueError(f"Reaching poses differ at seed {seed}")
        pairs.append({"seed": seed, "seconds": elapsed, "poses_sha256": checksums["baseline"]})
    before = median(p["seconds"]["baseline"] for p in pairs)
    after = median(p["seconds"]["optimized"] for p in pairs)
    return {
        "fitted_poses_per_seed": frame_count,
        "held_out_poses_per_seed": 10,
        "alternating_order": True,
        "exact_match": True,
        "pairs": pairs,
        "baseline_median_seconds": before,
        "optimized_median_seconds": after,
        "speedup": before / after,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True, help="Trusted local Git revision")
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", help="Override the final plan's seed list")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{args.baseline_ref}^{{commit}}"],
        text=True,
    ).strip()
    root = Path(__file__).resolve().parents[1]
    config = root / "configs/marvin_dual.json"
    plan = root / "configs/benchmark_final.json"
    inputs = {}
    documents = {}
    for path in (config, plan):
        original = subprocess.check_output(
            ["git", "show", f"{revision}:{path.relative_to(root).as_posix()}"]
        )
        if path.read_bytes() != original:
            parser.error(f"Reaching comparison requires unchanged {path.name}")
        inputs[path] = hashlib.sha256(original).hexdigest()
        documents[path] = json.loads(original)
    workload = documents[plan]
    seeds = args.seeds or workload["seeds"]
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error("Provide distinct nonnegative seeds")
    fingerprint = source_fingerprint(root / "omnicalib")
    urdf = args.asset_root.resolve() / documents[config]["urdf"]
    inputs[urdf] = file_sha256(urdf)
    spec, loaded, robot = assets.load_asset_config(config, args.asset_root)
    targets = assets._reaching_targets(spec, robot)
    with baseline_module(revision) as (baseline, baseline_hash):
        old_assets = importlib.import_module(f"{baseline.__package__}.assets")
        old_motion = importlib.import_module(f"{baseline.__package__}.motion")
        _, old_urdf, old_robot = old_assets.load_asset_config(config, args.asset_root)
        if loaded != urdf or old_urdf != urdf or old_robot.active_names != robot.active_names:
            raise ValueError("Reaching model or joint order differs")
        samplers = {
            "baseline": (old_motion.sample_reaching_poses, old_robot),
            "optimized": (motion.sample_reaching_poses, robot),
        }
        report = _measure(samplers, targets, seeds, workload["defaults"]["frames_count"])
    if source_fingerprint(root / "omnicalib") != fingerprint:
        raise RuntimeError("Numerical source changed during benchmark")
    if any(file_sha256(path) != digest for path, digest in inputs.items()):
        raise RuntimeError("Reaching inputs changed during benchmark")
    report.update(
        baseline_commit=revision,
        baseline_source_sha256=baseline_hash,
        candidate_source_sha256=fingerprint,
        config_sha256=inputs[config],
        plan_sha256=inputs[plan],
        urdf_sha256=inputs[urdf],
        environment=environment_versions(),
        cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        thread_variables={
            key: os.getenv(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        timed_region="Two sample_reaching_poses calls per seed, including unsuccessful attempts",
        validation="Synthetic joint vectors. No hardware evaluation.",
    )
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
