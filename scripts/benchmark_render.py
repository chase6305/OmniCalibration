#!/usr/bin/env python3
"""Compare first-hit depth, labels, normals and RSS in fresh CPU workers."""

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median


def _render_pass(render, robot, poses, surfaces, camera, intrinsics, cache):
    """Include sequence preparation in the first frame, exclude output hashing."""
    digest = hashlib.sha256()
    times = []
    draw = None
    for q in poses:
        started = time.perf_counter()
        if cache is None:
            image = render.render_depth(robot, q, surfaces, camera, intrinsics)
        elif hasattr(render, "_depth_renderer"):
            if draw is None:
                draw = render._depth_renderer(robot, surfaces, camera, intrinsics, cache=cache)
            image = draw(q)
        else:
            image = render.render_depth(robot, q, surfaces, camera, intrinsics, cache=cache)
        times.append(time.perf_counter() - started)
        digest.update(json.dumps(image.link_names).encode())
        for field in (image.depth, image.link_ids, image.normals_camera):
            digest.update(str((field.shape, field.dtype.str)).encode())
            digest.update(field.tobytes())
    return digest.hexdigest(), times


def _sequence(config, dataset, asset_root, warm_cache_mib=0):
    """Use synthetic truth only to replay the exact renderer inputs. No fitting here."""
    import resource

    import numpy as np

    from omnicalib import assets, render
    from omnicalib.dataset import load_dataset
    from omnicalib.render import Pinhole

    if Path(assets.__file__).resolve().parents[1] != Path.cwd():
        raise RuntimeError("Renderer worker imported the wrong source tree")
    spec, urdf, robot = assets.load_asset_config(config, asset_root)
    data = load_dataset(dataset, include_truth=True)
    if not data.truth or list(robot.active_names) != data.joint_names:
        raise ValueError("Expected a matching synthetic dataset with pose truth")
    poses = np.asarray(data.truth["actual_joint_positions"])
    if poses.shape != (len(data.frames), len(data.joint_names)):
        raise ValueError("Expected one true pose per frame")
    intrinsics = Pinhole(**data.metadata["intrinsics"])
    camera = np.asarray(data.truth["camera_transform"])
    links = spec["surface_links"] + spec.get("anchor_links", [])
    surfaces, sources = assets.sample_urdf_surfaces(urdf, links)
    args = (render, robot, poses, surfaces, camera, intrinsics)
    cache = None
    extra = {}
    if warm_cache_mib:
        if not hasattr(render, "RenderCache"):
            raise ValueError("Both revisions must support the render cache")
        cache = render.RenderCache(warm_cache_mib * 1024**2)
        first, _ = _render_pass(*args, cache)
        prior = cache.hits
    gc.collect()
    checksum, times = _render_pass(*args, cache)
    if cache is not None:
        if cache.hits - prior != len(poses):
            raise ValueError("Increase --warm-cache-mib to fit the full sequence")
        if checksum != first:
            raise RuntimeError("Cached rendering changed the image data")
        extra["cache_hits"] = cache.hits - prior
        extra["retained_pixel_bytes"] = cache.retained_bytes
    return {
        **extra,
        "sequence": {
            "pixels": len(poses) * intrinsics.width * intrinsics.height,
            "frames": len(poses),
            "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
            "mesh_sha256": [s["sha256"] for s in sources],
            "image_sha256": checksum,
        },
        "frame_seconds": times,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


# Import the measurement routine by file path while the worker's current
# directory selects the candidate or the archived package.
_WORKER = """
import json, runpy, sys
from pathlib import Path
measure = runpy.run_path(sys.argv[1])["_sequence"]
print(json.dumps(measure(*map(Path, sys.argv[2:5]), int(sys.argv[5]))))
"""


def main():
    from omnicalib.reporting import (
        environment_versions,
        file_sha256,
        source_fingerprint,
        write_json,
    )

    if __package__:
        from .benchmark_proximity import _isolated_python, baseline_module, execution_policy
    else:
        from benchmark_proximity import _isolated_python, baseline_module, execution_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True, help="Trusted local Git revision")
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, default=Path("outputs"))
    parser.add_argument("--mode", choices=("left", "right", "dual"), required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--warm-cache-mib", type=int, default=0,
        help="Prime a cache of this size, then time one full sequence of hits (default off)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warm_cache_mib < 0:
        parser.error("--warm-cache-mib must be nonnegative")
    if sys.platform != "linux" or args.repeats < 1:
        parser.error("Use Linux and a positive number of paired sequences")
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{args.baseline_ref}^{{commit}}"], text=True
    ).strip()
    root = Path(__file__).resolve().parents[1]
    name = f"configs/marvin_{args.mode}.json"
    config = root / name
    original = subprocess.check_output(["git", "show", f"{revision}:{name}"])
    if config.read_bytes() != original:
        parser.error("The two robot configurations must be identical")
    dataset = (args.datasets / f"marvin_{args.mode}.npz").resolve()
    dataset_hash = file_sha256(dataset)
    candidate_hash = source_fingerprint(root / "omnicalib")
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    inputs = [
        str(Path(__file__).resolve()),
        str(config),
        str(dataset),
        str(args.asset_root.resolve()),
        str(args.warm_cache_mib),
    ]
    measurements = {"baseline": [], "optimized": []}
    reference = None
    with baseline_module(revision) as (baseline, baseline_hash):
        policy = execution_policy(baseline)
        implementations = [("baseline", Path(baseline.__file__).parents[1]), ("optimized", root)]
        for repeat in range(args.repeats):
            for key, source in implementations if repeat % 2 == 0 else reversed(implementations):
                row = json.loads(_isolated_python(_WORKER, inputs, source, environment))
                sequence = row.pop("sequence")
                if reference is None:
                    reference = sequence
                if sequence != reference:
                    raise RuntimeError(
                        f"Renderer inputs or pixels differ for {key} pair {repeat + 1}"
                    )
                measurements[key].append(row)
                print(key, repeat + 1, sum(row["frame_seconds"]), row["peak_rss_bytes"], flush=True)
    if source_fingerprint(root / "omnicalib") != candidate_hash:
        raise RuntimeError("Numerical source changed during the measurement")
    if (
        config.read_bytes() != original
        or file_sha256(dataset) != dataset_hash
    ):
        raise RuntimeError("Renderer inputs changed during the measurement")
    seconds = {
        key: median(sum(row["frame_seconds"]) for row in rows) for key, rows in measurements.items()
    }
    write_json(
        args.output,
        {
            "mode": args.mode,
            "baseline_commit": revision,
            "baseline_source_sha256": baseline_hash,
            "candidate_source_sha256": candidate_hash,
            "environment": environment_versions(),
            "execution_policy": policy,
            "dataset_sha256": dataset_hash,
            "config_sha256": hashlib.sha256(original).hexdigest(),
            "repeats": args.repeats,
            "alternating_order": True,
            "exact_match": True,
            "sequence": reference,
            "median_sequence_seconds": seconds,
            "speedup": seconds["baseline"] / seconds["optimized"],
            "measurements": measurements,
            "warm_cache_mib": args.warm_cache_mib,
            "scope": (
                "Timed cache hits include sequence setup. Each fresh worker renders once "
                "before measurement. RSS includes loading and filling the cache."
                if args.warm_cache_mib else
                "Uncached rendering only. Each sequence uses one fresh process with initial "
                "full collection and automatic GC. RSS includes loading."
            ),
        },
    )


if __name__ == "__main__":
    main()
