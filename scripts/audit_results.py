#!/usr/bin/env python3
"""Check provenance, artifact consistency, and acceptance invariants of a batch."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from omnicalib.reporting import file_sha256, source_fingerprint, write_json

if __package__:
    from .compare_benchmarks import loads_strict
else:
    from compare_benchmarks import loads_strict


def read_json(path):
    try:
        return loads_strict(path.read_text())
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _require(condition, message):
    """The audit must run even when Python strips assert statements with -O."""
    if not condition:
        raise AssertionError(message)


def _json_digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _trial_digest(row, asset_root):
    """Preserve relative paths and content hashes across asset relocations."""

    def relative(filename):
        path = Path(filename).relative_to(asset_root)
        if ".." in path.parts:
            raise ValueError(f"Asset path leaves its recorded root: {filename}")
        return path.as_posix()

    record = row.copy()
    record.pop("source_sha256")
    result = row["result"].copy()
    record["result"] = result
    result.pop("elapsed_s", None)
    result.pop("render_seconds", None)
    result["urdf"] = relative(result["urdf"])
    result["mesh_sources"] = [
        {**mesh, "path": relative(mesh["path"])} for mesh in result["mesh_sources"]
    ]
    return _json_digest(record)


def audit_continuations(value, budget):
    """Check retained traces; copies in nested diagnostics are checked as well."""
    if isinstance(value, list):
        return sum(audit_continuations(item, budget) for item in value)
    if not isinstance(value, dict):
        return 0
    count = 0
    for name, item in value.items():
        if name == "local_continuation" and isinstance(item, dict) and item.get("used"):
            if "error" in item:
                _require(
                    not item["converged"] and isinstance(item["error"], str),
                    "Invalid continuation failure",
                )
            else:
                _require("continuation_history" in item, "Missing continuation history")
                _require(len(item["continuation_history"]) <= budget, "Continuation exceeded budget")
            count += 1
        count += audit_continuations(item, budget)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--asset-root", type=Path, help="relocate the original single asset root")
    parser.add_argument(
        "--digest", action="store_true",
        help="Include a reproducible SHA-256 of the complete batch with relative asset paths",
    )
    parser.add_argument(
        "--expect-digest", metavar="SHA256",
        help="Also require the complete batch to match a published result digest",
    )
    args = parser.parse_args()
    with_digest = args.digest or args.expect_digest is not None
    if with_digest and args.allow_incomplete:
        parser.error("A result digest requires a complete batch")
    manifest = read_json(args.directory / "manifest.json")
    fingerprint = manifest["source_sha256"]
    snapshot = args.directory / "source_snapshots" / fingerprint
    _require(
        source_fingerprint(snapshot / "omnicalib") == fingerprint, "Frozen source digest mismatch"
    )
    current_hash = source_fingerprint(Path(__file__).resolve().parents[1] / "omnicalib")
    for config in manifest["input_configs"].values():
        frozen = snapshot / "input_configs" / f"{config['sha256']}.json"
        _require(file_sha256(frozen) == config["sha256"], "Frozen configuration digest mismatch")
    cases = {c["id"]: c for c in manifest["plan"]["cases"]}
    expected = {(case, seed) for case in cases for seed in manifest["seeds"]}
    _require(
        len(expected) == len(manifest["plan"]["cases"]) * len(manifest["seeds"]),
        "Duplicate case or seed in benchmark manifest",
    )
    seen, asset_hashes, exceptional, rejected, inaccurate = set(), {}, [], [], []
    digests = []
    completed = accepted = 0
    for path in sorted((args.directory / "runs").glob("*.json")):
        row = read_json(path)
        key = row["case"], row["seed"]
        _require(key in expected and key not in seen, f"Unexpected/duplicate key {key}")
        seen.add(key)
        _require(row["source_sha256"] == fingerprint, f"Mixed source {key}")
        config = manifest["input_configs"][cases[row["case"]]["config"]]
        _require(row["config_sha256"] == config["sha256"], f"Mixed input config {key}")
        if "error" in row:
            exceptional.append({"case": key[0], "seed": key[1], "error": row["error"]})
            continue
        r = row["result"]
        if with_digest:
            digests.append(_trial_digest(row, config["asset_root"]))
        options = row["settings"].get("solver_options", {})
        continuation_budget = options.get("continuation_iterations")
        if continuation_budget is None:
            continuation_budget = row["settings"].get("outer_iterations", 12)
        audit_continuations(r.get("initialization", {}), continuation_budget)
        completed += 1
        _require(r["urdf_sha256"] == config["urdf_sha256"], f"Mixed URDF {key}")
        sources = r["mesh_sources"] + [{"path": r["urdf"], "sha256": r["urdf_sha256"]}]
        for source in sources:
            filename, digest = source["path"], source["sha256"]
            _require(
                asset_hashes.get(filename, digest) == digest,
                f"Asset changed across runs: {filename}",
            )
            asset_hashes[filename] = digest
        diag = r["diagnostics"]
        n = len(r["joint_names"])
        p = n + 6 * bool(r["estimate_camera"]) + bool(r.get("estimate_depth_scale", False))
        _require(diag["parameters"] == p and len(diag["sigma"]) == p, f"Parameter layout {key}")
        _require(0 <= diag["rank"] <= p, f"Invalid rank {key}")
        if diag["rank"] == p:
            covariance = np.asarray(diag["covariance"])
            _require(
                covariance.shape == (p, p) and np.isfinite(covariance).all(),
                f"Invalid covariance {key}",
            )
            np.testing.assert_allclose(
                np.diag(covariance), np.square(diag["sigma"]), rtol=1e-9, atol=1e-18
            )
        else:
            _require(diag["covariance"] is None, f"Covariance on a rank-deficient fit {key}")
        profile = r["residual_profile"]
        total = r["correspondences"]
        _require(profile["overall"]["count"] == total, f"Residual count {key}")
        _require(sum(x["count"] for x in profile["frames"]) == total, f"Frame counts {key}")
        _require(sum(x["count"] for x in profile["links"].values()) == total, f"Link counts {key}")
        np.testing.assert_allclose(
            profile["overall"]["rms_mm"], r["point_to_plane_rms_mm"], rtol=1e-10
        )
        if r["icp_converged"]:
            _require(
                all(h["solver_success"] for h in r["history"][-2:]),
                f"Unstable terminal solve {key}",
            )
        proposal = r["proposal"]
        _require(
            proposal["block_supported"] is (not proposal["block_reasons"]),
            f"Inconsistent proposal reasons {key}",
        )
        if proposal["block_supported"]:
            _require(
                r["success"] and r["icp_converged"] and r["quality_passed"] and not r["at_bounds"],
                f"Accepted fit failed quality checks {key}",
            )
            _require(diag["rank"] == p and all(diag["supported"]), f"Unsupported fit {key}")
            _require(
                all(d["decision"] == "propose" for d in proposal["parameters"][:n]),
                f"Accepted joint retained {key}",
            )
            accepted += 1
        else:
            _require(
                all(d["decision"] == "retain" for d in proposal["parameters"]),
                f"Rejected fit proposed a correction {key}",
            )
            rejected.append({"case": key[0], "seed": key[1], "reasons": proposal["block_reasons"]})
        if cases[key[0]].get("expected_observable", True) and r["max_joint_error_deg"] > 0.1:
            inaccurate.append(
                {
                    "case": key[0],
                    "seed": key[1],
                    "error_deg": r["max_joint_error_deg"],
                    "accepted": proposal["block_supported"],
                }
            )
    missing = sorted(expected - seen)
    if not args.allow_incomplete:
        _require(not missing, f"Missing {len(missing)} expected runs")
    if with_digest:
        _require(completed and not exceptional, "A result digest requires completed trials")
    original_roots = {Path(c["asset_root"]).resolve() for c in manifest["input_configs"].values()}
    if args.asset_root and len(original_roots) != 1:
        raise ValueError("A single --asset-root requires one original asset root")
    for filename, digest in asset_hashes.items():
        actual = Path(filename)
        if args.asset_root:
            actual = args.asset_root.resolve() / actual.relative_to(next(iter(original_roots)))
        _require(file_sha256(actual) == digest, f"Current asset differs: {filename}")
    result = {
        "source_sha256": fingerprint,
        "working_source_matches_snapshot": current_hash == fingerprint,
        "expected": len(expected),
        "recorded": len(seen),
        "completed": completed,
        "accepted": accepted,
        "missing": missing,
        "exceptional": exceptional,
        "rejected": rejected,
        "above_0p1deg_reference": inaccurate,
        "verified_asset_files": asset_hashes,
        "asset_root_override": str(args.asset_root.resolve()) if args.asset_root else None,
        "checked": [
            "strict JSON",
            "unique expected keys",
            "frozen source/config/URDF/mesh hashes",
            "parameter layout",
            "covariance units",
            "residual aggregation",
            "terminal solver stability",
            "retained continuation iteration caps and exception status",
            "whole-block acceptance decisions",
        ],
    }
    if with_digest:
        # Each record includes its case and seed. Sorting just the hashes
        # keeps the result independent of shard, filename and execution order.
        inputs = {k: manifest[k] for k in ("plan", "seeds", "environment")}
        digest = _json_digest({**inputs, "trials": sorted(digests)})
        if args.expect_digest is not None:
            _require(digest == args.expect_digest.lower(), f"Result digest mismatch: got {digest}")
        result["results_sha256"] = digest
    output = args.output or args.directory / "audit.json"
    write_json(output, result)
    if with_digest:
        print(f"Result SHA-256: {result['results_sha256']}")
    print(
        f"Audit passed: {len(seen)}/{len(expected)} records, {len(asset_hashes)} unchanged asset files; {output}"
    )


if __name__ == "__main__":
    main()
