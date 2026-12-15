#!/usr/bin/env python3
"""Time exact saved-observation replay against a trusted Git revision."""

import argparse
import gc
import hashlib
import importlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

from omnicalib import assets
from omnicalib.reporting import environment_versions, file_sha256, write_json

if __package__:
    from .benchmark_proximity import (
        add_baseline_arguments,
        baseline_module,
        execution_policy,
        source_fingerprint,
    )
    from .compare_benchmarks import differences
else:
    from benchmark_proximity import (
        add_baseline_arguments,
        baseline_module,
        execution_policy,
        source_fingerprint,
    )
    from compare_benchmarks import differences


def _replay_artifacts(output, manifest):
    """Keep each attempt's reports and inputs, including interrupted attempts."""
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f"{output.stem}_", dir=output.parent))
    write_json(directory / "manifest.json", manifest)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_baseline_arguments(parser)
    parser.add_argument("--datasets", type=Path, default=Path("outputs"))
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("left", "right", "dual"), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--reuse-model", action="store_true",
        help="Reuse verified geometry in the candidate only, starting with an empty cache",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{args.baseline_ref}^{{commit}}"], text=True
    ).strip()
    root = Path(__file__).resolve().parents[1]
    config_name = f"configs/marvin_{args.mode}.json"
    config = root / config_name
    config_bytes = config.read_bytes()
    original_config = subprocess.check_output(["git", "show", f"{revision}:{config_name}"])
    if config_bytes != original_config:
        parser.error("Replay requires identical baseline/current robot configuration")
    dataset = (args.datasets / f"marvin_{args.mode}.npz").resolve()
    dataset_hash = file_sha256(dataset)
    fingerprint = source_fingerprint(root / "omnicalib")
    options = {"trim_start_iteration": 2, "uncertainty_step_fraction": 0.05, "step_relaxation": 0.5}
    cache = assets.ModelCache() if args.reuse_model else None
    timings = {"baseline": [], "optimized": []}
    gc_policy = {
        "automatic_enabled": gc.isenabled(),
        "thresholds": list(gc.get_threshold()),
        "before_each_timed_call": "full collection, excluded from elapsed time",
    }
    with baseline_module(revision, args.baseline_extension) as (baseline, baseline_hash):
        policy = execution_policy(baseline)
        old_assets = importlib.import_module(f"{baseline.__package__}.assets")
        artifact_root = _replay_artifacts(args.output, {
            "baseline_commit": revision, "baseline_source_sha256": baseline_hash,
            "candidate_source_sha256": fingerprint, "dataset_sha256": dataset_hash,
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "solver_options": options, "repeats": args.repeats,
            "candidate_model_reuse": args.reuse_model,
            "environment": environment_versions(), "execution_policy": policy,
            "garbage_collection": gc_policy,
        })
        print(f"Replay artifacts: {artifact_root}", flush=True)
        for repeat in range(args.repeats):
            implementations = [("baseline", old_assets), ("optimized", assets)]
            if repeat % 2:
                implementations.reverse()
            reports = {}
            for name, implementation in implementations:
                extra = {"model_cache": cache} if name == "optimized" and cache is not None else {}
                gc.collect()
                started = time.perf_counter()
                result = implementation.calibrate_dataset(
                    config, dataset, asset_root=args.asset_root.resolve(),
                    outer_iterations=30, solver_options=options, **extra,
                )
                elapsed = time.perf_counter() - started
                timings[name].append(elapsed)
                reports[name] = result
                write_json(artifact_root / f"{name}_{repeat + 1}.json", result)
                print(f"{args.mode} repeat={repeat + 1} {name}: {elapsed:.3f}s", flush=True)
            changed = list(differences({"result": reports["baseline"]}, {"result": reports["optimized"]}))
            if changed:
                error = {"exact_match": False, "changed_paths": changed[:20],
                         "artifact_directory": str(artifact_root)}
                write_json(artifact_root / "summary.json", error)
                write_json(args.output, error)
                raise SystemExit("Replay outputs differ; full reports retained for inspection")
    if source_fingerprint(root / "omnicalib") != fingerprint:
        raise RuntimeError("Numerical source changed during benchmark")
    if file_sha256(dataset) != dataset_hash or config.read_bytes() != config_bytes:
        raise RuntimeError("Replay inputs changed during benchmark")
    before, after = median(timings["baseline"]), median(timings["optimized"])
    report = {
        "baseline_commit": revision, "baseline_source_sha256": baseline_hash,
        "candidate_source_sha256": fingerprint, "mode": args.mode,
        "dataset_sha256": dataset_hash, "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "environment": reports["optimized"]["environment"],
        "repeats": args.repeats, "alternating_order": True, "exact_match": True,
        "timings_seconds": timings, "baseline_median_seconds": before,
        "optimized_median_seconds": after, "speedup": before / after,
        "timed_region": "calibrate_dataset including model loading, indexing, solving and reporting",
        "validation": "Saved synthetic observations; not hardware accuracy",
        "artifact_directory": str(artifact_root),
        "execution_policy": policy,
        "garbage_collection": gc_policy,
    }
    if cache is not None:
        report["candidate_model_cache"] = {"hits": cache.hits, "misses": cache.misses}
    write_json(artifact_root / "summary.json", report)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
