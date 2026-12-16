#!/usr/bin/env python3
"""Compare complete batches exactly after a behavior-preserving source refactor.

Unlike merge_benchmarks, this permits different source fingerprints. Audit each
batch separately first. Only the run's source hash and two measured wall-clock
fields are excluded; estimates, diagnostics, histories and decisions must match.
"""

import argparse
import json
import math
from pathlib import Path

from omnicalib.reporting import write_json

IGNORED_PATHS = {
    ("source_sha256",),
    ("result", "elapsed_s"),
    ("result", "render_seconds"),
}
_CHECK_DEPTH = max(map(len, IGNORED_PATHS))


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite JSON number: {value}")
    return number


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                raise ValueError(f"Duplicate JSON key: {key}")
            seen.add(key)
    return result


def loads_strict(text):
    """Decode one JSON document, rejecting duplicate keys and non-finite numbers."""
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_keys,
    )


def _read_json(path):
    return loads_strict(path.read_text())


def _record(path, source):
    row = _read_json(path)
    key = row["case"], row["seed"]
    if row["source_sha256"] != source:
        raise ValueError(f"Mixed source fingerprints in {path.parent.parent}: {key}")
    return key, row


def _ordered_records(directory, manifest):
    """Validate each planned case/seed once and yield pairs in report order."""
    remaining = {
        (case["id"], seed) for case in manifest["plan"]["cases"] for seed in manifest["seeds"]
    }
    if len(remaining) != len(manifest["plan"]["cases"]) * len(manifest["seeds"]):
        raise ValueError(f"Duplicate cases or seeds in {directory}'s plan")
    if not remaining:
        raise ValueError(f"Empty comparison plan in {directory}")

    # Both normal and merged filenames typically arrive in case/seed order.
    # Keep only paths for renamed or out-of-order runs. The JSON determines
    # identity, and an out-of-order file is checked again when consumed.
    source = manifest["source_sha256"]
    order = iter(sorted(remaining))
    wanted = next(order)
    pending = {}
    for path in sorted((directory / "runs").glob("*.json")):
        key, row = _record(path, source)
        if key not in remaining:
            raise ValueError(f"Unexpected or duplicate case/seed in {directory}: {key}")
        remaining.remove(key)
        if key != wanted:
            pending[key] = path
            continue
        yield key, row
        wanted = next(order, None)
        while wanted in pending:
            key, row = _record(pending.pop(wanted), source)
            if key != wanted:
                raise ValueError(f"Changed case/seed during comparison in {directory}: {wanted}")
            yield key, row
            wanted = next(order, None)
    if remaining:
        raise ValueError(f"Incomplete or unexpected cases in {directory}")


def load_batch(directory):
    """Materialize a validated batch for callers needing random access."""
    manifest = _read_json(directory / "manifest.json")
    return manifest, dict(_ordered_records(directory, manifest))


def _same_json(before, after):
    """Compare decoded JSON without building paths. True, 1 and 1.0 are distinct."""
    kind = type(before)
    if kind is not type(after):
        return False
    if kind is dict:
        if len(before) != len(after):
            return False
        for key, value in before.items():
            if key not in after or not _same_json(value, after[key]):
                return False
        return True
    if kind is list:
        if len(before) != len(after):
            return False
        for left, right in zip(before, after, strict=True):
            if not _same_json(left, right):
                return False
        return True
    return before == after


def differences(before, after, path=()):
    """Yield changed paths; do not round away numerical or status changes."""
    if path in IGNORED_PATHS:
        return
    # Past the exclusions, most histories and covariance matrices are
    # identical. Only traverse a changed subtree again to report its paths.
    if len(path) == _CHECK_DEPTH and _same_json(before, after):
        return
    if type(before) is not type(after):
        yield path
    elif isinstance(before, dict):
        for key in sorted(before.keys() | after.keys()):
            if key not in before or key not in after:
                yield (*path, key)
            else:
                yield from differences(before[key], after[key], (*path, key))
    elif isinstance(before, list):
        if len(before) != len(after):
            yield path
        else:
            for index, (left, right) in enumerate(zip(before, after, strict=True)):
                yield from differences(left, right, (*path, index))
    elif before != after:
        yield path


def compare_batches(baseline, candidate):
    before_manifest = _read_json(baseline / "manifest.json")
    after_manifest = _read_json(candidate / "manifest.json")
    for key in ("plan", "seeds", "environment"):
        if not _same_json(before_manifest[key], after_manifest[key]):
            raise ValueError(f"Comparison {key} differs")
    before_rows = _ordered_records(baseline, before_manifest)
    after_rows = _ordered_records(candidate, after_manifest)
    changed = []
    difference_count = exception_count = compared = 0
    for (key, before), (other, after) in zip(before_rows, after_rows, strict=True):
        if key != other:
            raise ValueError("Comparison case/seed sets differ")
        compared += 1
        exception_count += "error" in after
        for path in differences(before, after):
            difference_count += 1
            if len(changed) < 20:
                changed.append({"case": key[0], "seed": key[1], "path": list(path)})
    return {
        "baseline_source_sha256": before_manifest["source_sha256"],
        "candidate_source_sha256": after_manifest["source_sha256"],
        "compared_runs": compared,
        "exception_records": exception_count,
        "exact_data_match": difference_count == 0,
        "passed": difference_count == 0 and exception_count == 0,
        "difference_count": difference_count,
        "first_differences": changed,
        "excluded_paths": [list(path) for path in sorted(IGNORED_PATHS)],
        "validation": "Synthetic regression comparison; not hardware accuracy",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = compare_batches(args.baseline, args.candidate)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    if args.output:
        write_json(args.output, report)
    print(
        f"Compared {report['compared_runs']} runs: "
        f"{report['difference_count']} changed data fields, "
        f"{report['exception_records']} exception records"
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
