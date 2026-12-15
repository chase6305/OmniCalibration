#!/usr/bin/env python3
"""Merge disjoint checkpointed batches from one frozen implementation/plan."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from omnicalib.reporting import write_json

if __package__:
    from .benchmark import CheckpointSamples, check_run_keys
    from .compare_benchmarks import loads_strict
else:
    from benchmark import CheckpointSamples, check_run_keys
    from compare_benchmarks import loads_strict


def _read_checkpoint(path):
    # Keep the exact bytes that were validated, even if a producer replaces
    # the original checkpoint while the merge is in progress.
    content = path.read_bytes()
    text = content.decode("utf-8")
    try:
        return loads_strict(text), content
    except ValueError:
        # Preserve legacy normalization of duplicate keys and non-finite
        # values. Never publish nonstandard JSON verbatim.
        return json.loads(text), None


def _publish_checkpoint(path, row, content):
    if content is None:
        write_json(path, row)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temporary:
            temporary.write(content)
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    manifests = [
        json.loads((directory / "manifest.json").read_text()) for directory in args.directories
    ]
    first = manifests[0]
    fingerprint = first["source_sha256"]
    canonical_plan = json.dumps(first["plan"], sort_keys=True)
    if any(
        m["source_sha256"] != fingerprint
        or m.get("triangle_backend") != first.get("triangle_backend")
        or json.dumps(m["plan"], sort_keys=True) != canonical_plan
        for m in manifests
    ):
        raise SystemExit("Cannot combine different implementations, triangle backends or plans")
    # The merged manifest describes one environment. Resume and comparison
    # both rely on it for every checkpoint, including those from later shards.
    if any(m.get("environment") != first.get("environment") for m in manifests):
        raise SystemExit("Cannot combine different benchmark environments")
    expected_configs = {
        name: (value["sha256"], value["urdf_sha256"])
        for name, value in first.get("input_configs", {}).items()
    }
    for manifest in manifests:
        check_run_keys(manifest["plan"], manifest["seeds"])
        got = {
            name: (value["sha256"], value["urdf_sha256"])
            for name, value in manifest.get("input_configs", {}).items()
        }
        if got != expected_configs:
            raise SystemExit("Input configurations or URDF hashes differ")
    seeds = sorted({seed for manifest in manifests for seed in manifest["seeds"]})
    cases = {case["id"] for case in first["plan"]["cases"]}
    settings = {}
    samples = CheckpointSamples(first["plan"], seeds)
    duplicates = 0
    for directory in args.directories:
        for path in sorted((directory / "runs").glob("*.json")):
            row, content = _read_checkpoint(path)
            if (
                row.get("source_sha256") != fingerprint
                or row["case"] not in cases
                or row["seed"] not in seeds
            ):
                continue
            key = row["case"], row["seed"]
            if key in settings:
                duplicates += 1
                if settings[key] != row["settings"]:
                    raise SystemExit("Duplicate experiment has different settings")
                continue
            settings[key] = row["settings"]
            samples.add(row)
            target = args.output / "runs" / f"{key[0]}__seed_{key[1]}.json"
            _publish_checkpoint(target, row, content)
    snapshot = args.output / "source_snapshots" / fingerprint
    if not snapshot.exists():
        shutil.copytree(args.directories[0] / "source_snapshots" / fingerprint, snapshot)
    manifest = {
        **first,
        "seeds": seeds,
        "render_cache_limits_mib": sorted(
            {limit for m in manifests for limit in m.get("render_cache_limits_mib", [0])}
        ),
        "model_reuse_modes": sorted(
            {mode for m in manifests for mode in m.get("model_reuse_modes", [False])}
        ),
        "run_orders": sorted(
            {order for m in manifests for order in m.get("run_orders", ["plan"])}
        ),
        "merged_from": [str(d) for d in args.directories],
        "merged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duplicate_checkpoints_ignored": duplicates,
    }
    for value in manifest.get("input_configs", {}).values():
        value["snapshot"] = str(snapshot / "input_configs" / f"{value['sha256']}.json")
    total = len(seeds) * len(cases)
    summary = samples.summarize()
    write_json(args.output / "manifest.json", manifest)
    write_json(
        args.output / "summary.json",
        {
            **manifest,
            "completed_runs": summary.total,
            "planned_runs": total,
            "groups": summary.groups(),
        },
    )
    print(f"Merged {summary.total}/{total} unique experiments -> {args.output}")
    if args.require_complete and summary.total != total:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
