#!/usr/bin/env python3
"""Checkpointed synthetic benchmark. All estimators see observations only."""

import argparse
import hashlib
import importlib
import json
import os
import shutil
import time
import traceback
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

# Avoid oversubscribing the shared workstation; set before importing NumPy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from omnicalib.assets import ModelCache, run_asset_demo
from omnicalib.proximity import triangle_backend
from omnicalib.render import DepthNoise, RenderCache
from omnicalib.reporting import environment_versions, file_sha256, write_json
from omnicalib.reporting import source_fingerprint as package_fingerprint

# Load numerical modules before recording a source snapshot. Later edits to
# working files do not alter this benchmark process's imported implementation.
for module_name in ("dataset", "excitation"):
    importlib.import_module(f"omnicalib.{module_name}")


def source_fingerprint(root):
    return package_fingerprint(root / "omnicalib")


def _case_settings(plan, case):
    return {**plan.get("defaults", {}), **case.get("settings", {})}


def check_run_keys(plan, seeds):
    """Every trial must have a distinct checkpoint even before the first fit."""
    cases = plan["cases"]
    if len({case["id"] for case in cases}) != len(cases) or len(set(seeds)) != len(seeds):
        raise SystemExit("Duplicate case IDs or seeds in benchmark")


def _trials(plan, cases, seeds, order):
    """Keep each case's seed order while optionally shortening the gap between views."""
    if order == "plan":
        yield from product(cases, seeds)
        return

    # Grouping is only a scheduling hint. The model and image caches still
    # validate the actual assets, camera and transforms before every reuse.
    models = defaultdict(list)
    for case in cases:
        settings = _case_settings(plan, case)
        model = case["config"], bool(settings.get("include_anchor", True))
        models[model].append((str(settings.get("posture_mode", "random")), case))
    for group in models.values():
        # Keep reaching poses from evicting random poses between noise variants.
        group.sort(key=lambda item: item[0])
        for seed in seeds:
            for _, case in group:
                yield case, seed


def verify_resume_inputs(
    directory, previous, plan, seeds, fingerprint, environment, root, asset_root_override=None,
    *, backend=None, retain=None,
):
    """Validate inputs before changing metadata and index each verified run.

    By default keep paths for callers inspecting the batch. During a resume,
    retain(row) extracts the data needed for reporting while the row is open.
    """
    for name, old, new in (
        ("source", previous["source_sha256"], fingerprint),
        ("plan", previous["plan"], plan),
        ("seeds", sorted(previous["seeds"]), sorted(seeds)),
        ("environment", previous["environment"], environment),
        ("triangle backend", previous.get("triangle_backend"), backend),
    ):
        if old != new:
            raise ValueError(f"Resume {name} differs; use a new output directory")
    for name, recorded in previous["input_configs"].items():
        path = (root / name).resolve()
        if file_sha256(path) != recorded["sha256"]:
            raise ValueError("Resume config differs; use a new output directory")
        config = json.loads(path.read_text())
        base = (
            Path(asset_root_override).resolve()
            if asset_root_override
            else (path.parent.parent / config["asset_root"]).resolve()
        )
        if base != Path(recorded["asset_root"]).resolve():
            raise ValueError("Resume asset location differs; use a new output directory")
        if file_sha256(base / config["urdf"]) != recorded["urdf_sha256"]:
            raise ValueError("Resume URDF differs; use a new output directory")
    cases = {case["id"]: case for case in plan["cases"]}
    run_seeds = set(seeds)
    checkpoints, checked = {}, set()
    for path in (directory / "runs").glob("*.json"):
        row = json.loads(path.read_text())
        if row.get("source_sha256") != fingerprint:
            raise ValueError("Existing runs use a different source; use a new output directory")
        # Merged runs have no settings hash in their filenames. Use their
        # verified case and seed to resume either naming convention.
        key = row.get("case"), row.get("seed")
        case = cases.get(key[0])
        if case is None or key[1] not in run_seeds or key in checkpoints:
            raise ValueError(f"Unexpected or duplicate checkpoint {key}")
        config = previous["input_configs"][case["config"]]
        if (
            row.get("config_sha256") != config["sha256"]
            or row.get("settings") != _case_settings(plan, case)
            or row.get("expected_observable", True) != case.get("expected_observable", True)
            or ("result" not in row and "error" not in row)
        ):
            raise ValueError(f"Checkpoint {key} differs from the frozen plan")
        for mesh in row.get("result", {}).get("mesh_sources", []):
            mesh_key = mesh["path"], mesh["sha256"]
            if mesh_key not in checked:
                if file_sha256(mesh["path"]) != mesh["sha256"]:
                    raise ValueError("Resume mesh differs; use a new output directory")
                checked.add(mesh_key)
        checkpoints[key] = path if retain is None else retain(row)
    return checkpoints


@dataclass(slots=True)
class _Sample:
    """One successful or rejected fit, without its meshes, history or covariance."""

    success: bool
    converged: bool
    full_rank: bool
    accepted: bool
    standardized: list
    metrics: dict


class _CaseSummary:
    """Retain only values used by the published statistics for one case."""

    _METRICS = (
        "max_joint_error_deg",
        "rms_joint_error_deg",
        "heldout_model_point_rms_mm",
        "chest_translation_error_mm",
        "chest_rotation_error_deg",
        "elapsed_s",
        "depth_scale_error_ppm",
        "depth_scale",
        "heldout_model_point_before_rms_mm",
        "heldout_camera_point_rms_mm",
        "heldout_camera_point_before_rms_mm",
    )

    def __init__(self):
        self.counts = {
            "runs": 0,
            "completed": 0,
            "solver_successes": 0,
            "converged": 0,
            "full_rank": 0,
            "accepted": 0,
            "within_0p1deg_reference": 0,
        }
        self.standardized = []
        self.metrics = {name: [] for name in self._METRICS}
        self._cached = None

    @classmethod
    def sample(cls, record):
        if "error" in record:
            return None
        row = record["result"]
        diag = row["diagnostics"]
        n = len(row["joint_names"])
        full_rank = diag["rank"] == diag["parameters"]
        standardized = []
        if full_rank:
            sigma_deg = np.rad2deg(np.asarray(diag["sigma"][:n], dtype=float))
            errors = np.asarray(row["joint_error_deg"])
            finite = np.isfinite(sigma_deg) & (sigma_deg > 0)
            standardized = (errors[finite] / sigma_deg[finite]).tolist()
        return _Sample(
            success=row["success"],
            converged=row["icp_converged"],
            full_rank=full_rank,
            accepted=all(p["decision"] == "propose" for p in row["proposal"]["parameters"][:n]),
            standardized=standardized,
            metrics={key: row[key] for key in cls._METRICS if key in row},
        )

    def add(self, sample):
        self._cached = None
        counts = self.counts
        counts["runs"] += 1
        if sample is None:
            return
        counts["completed"] += 1
        counts["solver_successes"] += sample.success
        counts["converged"] += sample.converged
        counts["full_rank"] += sample.full_rank
        counts["accepted"] += sample.accepted
        counts["within_0p1deg_reference"] += sample.metrics["max_joint_error_deg"] <= 0.1
        self.standardized.extend(sample.standardized)
        for key, value in sample.metrics.items():
            self.metrics[key].append(value)

    def snapshot(self):
        if self._cached is not None:
            return self._cached
        summary = self.counts.copy()
        if self.standardized:
            standardized = np.asarray(self.standardized)
            summary["marginal_95pct_coverage"] = float(np.mean(np.abs(standardized) <= 1.96))
            summary["rms_standardized_error"] = float(np.sqrt(np.mean(standardized**2)))
        for metric, values in self.metrics.items():
            if not values:
                continue
            data = np.asarray(values)
            summary[metric] = {
                "mean": float(data.mean()),
                "median": float(np.median(data)),
                "p95": float(np.quantile(data, 0.95)),
                "max": float(data.max()),
            }
        self._cached = summary
        return summary


class BatchSummary:
    """Update only changed cases when publishing a new checkpoint."""

    def __init__(self):
        self._groups = defaultdict(_CaseSummary)
        self.total = 0
        self.failed = False

    def add(self, record):
        self.add_sample(record["case"], _CaseSummary.sample(record))

    def add_sample(self, case, sample):
        self._groups[case].add(sample)
        self.total += 1
        self.failed |= sample is None

    def groups(self, case_order=None):
        """Build a JSON-ready mapping, sharing entries for unchanged cases."""
        names = self._groups if case_order is None else case_order
        return {name: self._groups[name].snapshot() for name in names if name in self._groups}


class CheckpointSamples:
    """Reduce unordered checkpoints in manifest order, just like a fresh batch."""

    def __init__(self, plan, seeds):
        self._cases = {case["id"]: {} for case in plan["cases"]}
        self._order = {seed: index for index, seed in enumerate(seeds)}

    def add(self, record):
        case, seed = record["case"], record["seed"]
        samples = self._cases.get(case)
        if samples is None or seed not in self._order or seed in samples:
            raise ValueError(f"Unexpected or duplicate checkpoint {(case, seed)}")
        samples[seed] = _CaseSummary.sample(record)

    def summarize(self):
        # Even last-bit differences in sums depend on the order of inputs.
        # Sort just the available seeds, keeping partial batches sparse.
        summary = BatchSummary()
        for case, samples in self._cases.items():
            for seed in sorted(samples, key=self._order.__getitem__):
                summary.add_sample(case, samples[seed])
        return summary


def summarize(records):
    summary = BatchSummary()
    for row in records:
        summary.add(row)
    return summary.groups()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/benchmark_development.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark_development"))
    parser.add_argument("--case", action="append", help="run only selected case IDs")
    parser.add_argument("--seeds", type=int, nargs="+", help="override plan seeds")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument(
        "--order", choices=("plan", "model-seed"), default="plan",
        help="Run all seeds per case (default) or group cases by robot config, anchors and "
        "seed to reuse views with a small render cache",
    )
    parser.add_argument(
        "--reuse-model", action="store_true",
        help="Keep one verified model and its triangle indices between fits in this process",
    )
    parser.add_argument(
        "--render-cache-mib", type=int, default=0,
        help="Reuse clean images up to this many MiB of pixel data and indices (default 0)",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="recompute metrics from the existing source-version runs",
    )
    args = parser.parse_args()
    if args.render_cache_mib < 0:
        parser.error("--render-cache-mib must be nonnegative")
    root = Path(__file__).resolve().parents[1]
    if args.summarize_only:
        manifest = json.loads((args.output / "manifest.json").read_text())
        check_run_keys(manifest["plan"], manifest["seeds"])
        samples = CheckpointSamples(manifest["plan"], manifest["seeds"])
        for path in (args.output / "runs").glob("*.json"):
            row = json.loads(path.read_text())
            if row.get("source_sha256") == manifest["source_sha256"]:
                try:
                    samples.add(row)
                except ValueError as error:
                    raise SystemExit(str(error)) from None
        summary = samples.summarize()
        write_json(
            args.output / "summary.json",
            {
                **manifest,
                "completed_runs": summary.total,
                "planned_runs": len(manifest["plan"]["cases"]) * len(manifest["seeds"]),
                "groups": summary.groups(),
            },
        )
        print(f"Summary: {args.output / 'summary.json'}")
        return
    summary = BatchSummary()
    plan = json.loads(args.plan.read_text())
    cache = RenderCache(args.render_cache_mib * 1024**2) if args.render_cache_mib else None
    model_cache = ModelCache() if args.reuse_model else None
    seeds = plan["seeds"] if args.seeds is None else args.seeds
    check_run_keys(plan, seeds)
    fingerprint = source_fingerprint(root)
    manifest = {
        "source_sha256": fingerprint,
        "triangle_backend": triangle_backend(),
        "render_cache_limits_mib": [args.render_cache_mib],
        "model_reuse_modes": [args.reuse_model],
        "run_orders": [args.order],
        "plan": plan,
        "seeds": seeds,
        "environment": environment_versions(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "validation": "synthetic modeled geometry; no hardware or control",
    }
    existing_manifest = args.output / "manifest.json"
    checkpoints = {}
    if existing_manifest.exists():
        if not args.resume:
            raise SystemExit("Batch already exists; use --resume or a new output directory")
        previous = json.loads(existing_manifest.read_text())

        def retain(row):
            if args.case is None or row["case"] in args.case:
                return _CaseSummary.sample(row)
            return None

        try:
            checkpoints = verify_resume_inputs(
                args.output,
                previous,
                plan,
                seeds,
                fingerprint,
                manifest["environment"],
                root,
                args.asset_root,
                backend=manifest["triangle_backend"], retain=retain,
            )
        except (ValueError, FileNotFoundError) as error:
            raise SystemExit(str(error)) from None
        # Preserve merge provenance. The cache can be resized between
        # processes, so keep every limit used for timing interpretation.
        manifest = {**previous, **manifest}
        manifest["render_cache_limits_mib"] = sorted(
            set(previous.get("render_cache_limits_mib", [0])) | {args.render_cache_mib}
        )
        manifest["model_reuse_modes"] = sorted(
            set(previous.get("model_reuse_modes", [False])) | {args.reuse_model}
        )
        manifest["run_orders"] = sorted(set(previous.get("run_orders", ["plan"])) | {args.order})
        manifest["started_utc"] = previous["started_utc"]
        manifest["resumed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    elif any((args.output / "runs").glob("*.json")):
        raise SystemExit("Existing runs have no manifest. Use a new output directory.")
    snapshot = args.output / "source_snapshots" / fingerprint
    if not snapshot.exists():
        snapshot.mkdir(parents=True)
        for folder in ("omnicalib", "configs"):
            shutil.copytree(
                root / folder, snapshot / folder,
                ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyd"),
            )
        for filename in ("pyproject.toml", "setup.py", "requirements-lock.txt"):
            shutil.copy2(root / filename, snapshot / filename)
        shutil.copy2(Path(__file__), snapshot / "benchmark.py")
    input_configs = {}
    for case in plan["cases"]:
        name = case["config"]
        if name in input_configs:
            continue
        source_config = (root / name).resolve()
        config_bytes = source_config.read_bytes()
        config_hash = hashlib.sha256(config_bytes).hexdigest()
        config = json.loads(config_bytes)
        asset_root = (
            args.asset_root.resolve()
            if args.asset_root
            else (source_config.parent.parent / config["asset_root"]).resolve()
        )
        destination = snapshot / "input_configs" / f"{config_hash}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(config_bytes)
        input_configs[name] = {
            "snapshot": str(destination),
            "sha256": config_hash,
            "asset_root": str(asset_root),
            "urdf_sha256": file_sha256(asset_root / config["urdf"]),
        }
    # Publish once, with all inputs in place. An interrupted setup must not
    # replace the previous checkpoint with an incomplete manifest.
    manifest["input_configs"] = input_configs
    write_json(args.output / "manifest.json", manifest)
    cases = [c for c in plan["cases"] if args.case is None or c["id"] in args.case]
    case_order = [c["id"] for c in cases]
    total = len(cases) * len(seeds)
    for index, (case, seed) in enumerate(_trials(plan, cases, seeds, args.order)):
        # Cached samples, including recorded failures, appear exactly where
        # a fresh fit would have been added in this execution order.
        identity = case["id"], seed
        if identity in checkpoints:
            summary.add_sample(case["id"], checkpoints[identity])
            print(f"[{index + 1}/{total}] cached {case['id']} seed={seed}", flush=True)
            if index + 1 < total:
                continue
        else:
            settings = _case_settings(plan, case)
            key = hashlib.sha256(
                json.dumps(
                    {
                        "source": fingerprint,
                        "settings": settings,
                        "case": case,
                        "seed": seed,
                        "config_sha256": input_configs[case["config"]]["sha256"],
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()[:12]
            path = args.output / "runs" / f"{case['id']}__seed_{seed}__{key}.json"
            print(f"[{index + 1}/{total}] {case['id']} seed={seed}", flush=True)
            record = {
                "case": case["id"],
                "seed": seed,
                "source_sha256": fingerprint,
                "config_sha256": input_configs[case["config"]]["sha256"],
                "settings": settings,
                "expected_observable": case.get("expected_observable", True),
            }
            started = time.perf_counter()
            try:
                call_settings = settings.copy()
                noise = DepthNoise(
                    **call_settings.pop("depth_noise", {"sigma_m": settings.get("noise_m", 0.0002)})
                )
                input_config = input_configs[case["config"]]
                call_settings.setdefault("asset_root", input_config["asset_root"])
                result = run_asset_demo(
                    input_config["snapshot"], seed=seed, depth_noise=noise,
                    render_cache=cache, model_cache=model_cache, **call_settings,
                )
                if result["urdf_sha256"] != input_config["urdf_sha256"]:
                    raise RuntimeError("Input URDF changed during benchmark")
                result["elapsed_s"] = time.perf_counter() - started
                result["depth_noise"] = asdict(noise)
                record["result"] = result
                print(
                    f"  max={result['max_joint_error_deg']:.5g}deg rank={result['diagnostics']['rank']}/{result['diagnostics']['parameters']} converged={result['icp_converged']} time={result['elapsed_s']:.1f}s",
                    flush=True,
                )
            except Exception as error:
                record["error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                }
                print(f"  ERROR: {type(error).__name__}: {error}", flush=True)
            write_json(path, record)
            summary.add(record)
        write_json(
            args.output / "summary.json",
            {
                **manifest,
                "completed_runs": summary.total,
                "planned_runs": total,
                "groups": summary.groups(case_order),
            },
        )
    if model_cache is not None:
        print(
            f"Model cache in this process had {model_cache.hits} hits "
            f"and {model_cache.misses} misses"
        )
    if cache is not None:
        print(
            f"Render cache in this process used {cache.retained_bytes} bytes "
            f"with {cache.hits} hits and {cache.misses} misses"
        )
    if summary.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
