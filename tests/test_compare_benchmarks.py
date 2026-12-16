import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import compare_benchmarks
from scripts.compare_benchmarks import compare_batches, differences


@pytest.mark.parametrize(
    "before,after",
    [
        ({"offset": 0.1}, {"offset": 0.10000000000001}),
        ({"success": True}, {"success": False}),
        ({"history": [1, 2]}, {"history": [1]}),
        ({"success": True}, {"success": 1}),
        ({"rank": 12}, {}),
        ({"quality": {"elapsed_s": 1}}, {"quality": {"elapsed_s": 2}}),
    ],
)
def test_comparison_does_not_hide_numbers_status_or_schema_changes(before, after):
    assert list(differences(before, after))


def test_equal_histories_skip_path_construction_but_keep_typed_changes_in_order():
    sample = {"step": 1, "success": True, "covariance": [[1.0, 0.0], [0.0, 1.0]]}
    reordered = dict(reversed(list(sample.items())))
    left = {"result": {"history": [sample, sample], "elapsed_s": 1.0}}
    right = {"result": {"history": [reordered, reordered], "elapsed_s": 2.0}}
    assert not list(differences(left, right))
    right["result"]["history"][1] = {
        "step": 1.0, "success": 1, "covariance": [[1, 0.0], [0.0, 1.0]]
    }
    assert list(differences(left, right)) == [
        ("result", "history", 1, "covariance", 0, 0),
        ("result", "history", 1, "step"),
        ("result", "history", 1, "success"),
    ]


def test_strict_reader_names_first_repeated_key_in_nested_object():
    with pytest.raises(ValueError, match="Duplicate JSON key: b"):
        compare_benchmarks.loads_strict('{"result":{"a":0,"b":0,"b":1,"a":1}}')


def _batch(directory, source):
    (directory / "runs").mkdir(parents=True)
    manifest = {
        "source_sha256": source,
        "plan": {"cases": [{"id": "left"}]},
        "seeds": [7],
        "environment": {"python": "3.10"},
    }
    row = {
        "case": "left",
        "seed": 7,
        "source_sha256": source,
        "config_sha256": "same input",
        "result": {"offsets": [0.01], "elapsed_s": 1.0, "render_seconds": 0.5},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "runs/left.json").write_text(json.dumps(row))
    return row


@pytest.mark.parametrize("key", ["plan", "seeds", "environment"])
def test_manifest_comparison_keeps_numeric_types_distinct(tmp_path, key):
    before, after = tmp_path / "before", tmp_path / "after"
    for root, value in [(before, 7), (after, 7.0)]:
        _batch(root, root.name)
        path = root / "manifest.json"
        manifest = json.loads(path.read_text())
        if key == "seeds":
            manifest[key] = [value]
        else:
            manifest[key]["nested"] = [{"value": value}]
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=f"Comparison {key} differs"):
        compare_batches(before, after)


def test_only_source_hash_and_known_timing_fields_can_differ(tmp_path):
    baseline, candidate = tmp_path / "before", tmp_path / "after"
    _batch(baseline, "old source")
    row = _batch(candidate, "new source")
    row["result"]["elapsed_s"] = 99.0
    row["result"]["render_seconds"] = 10.0
    (candidate / "runs/left.json").write_text(json.dumps(row))
    report = compare_batches(baseline, candidate)
    assert report["exact_data_match"] and report["compared_runs"] == 1
    row["config_sha256"] = "changed input"
    (candidate / "runs/left.json").write_text(json.dumps(row))
    assert not compare_batches(baseline, candidate)["exact_data_match"]


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate",
        "source",
        "plan",
        "nonfinite",
        "overflow",
        "duplicate_key",
        "duplicate_seed",
    ],
)
def test_incomplete_or_incompatible_batches_cannot_claim_equivalence(tmp_path, problem):
    baseline, candidate = tmp_path / "before", tmp_path / "after"
    _batch(baseline, "old")
    row = _batch(candidate, "new")
    path = candidate / "runs/left.json"
    if problem == "missing":
        path.unlink()
    elif problem == "duplicate":
        (candidate / "runs/copy.json").write_text(path.read_text())
    elif problem == "source":
        row["source_sha256"] = "unexpected"
        path.write_text(json.dumps(row))
    elif problem == "plan":
        manifest_path = candidate / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["plan"]["purpose"] = "changed plan"
        manifest_path.write_text(json.dumps(manifest))
    elif problem == "nonfinite":
        row["result"]["offsets"] = [float("nan")]
        path.write_text(json.dumps(row))
    elif problem == "overflow":
        path.write_text(path.read_text().replace("0.01", "1e999"))
    elif problem == "duplicate_key":
        path.write_text(path.read_text().replace('"seed": 7', '"seed": 7, "seed": 7'))
    else:
        manifest_path = candidate / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["seeds"] = [7, 7]
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        compare_batches(baseline, candidate)


def test_identical_exceptions_do_not_count_as_passing_numerical_regression(tmp_path):
    baseline, candidate = tmp_path / "before", tmp_path / "after"
    for directory in (baseline, candidate):
        row = _batch(directory, directory.name)
        del row["result"]
        row["error"] = {"type": "ValueError", "message": "no correspondences"}
        (directory / "runs/left.json").write_text(json.dumps(row))
    report = compare_batches(baseline, candidate)
    assert report["exact_data_match"]
    assert report["exception_records"] == 1
    assert not report["passed"]


def _multi_seed_batch(directory, seeds, *, change=False):
    row = _batch(directory, directory.name)
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "seeds": sorted(seeds)}))
    (directory / "runs/left.json").unlink()
    for i, seed in enumerate(seeds):
        row["seed"] = seed
        row["result"]["offsets"] = [seed + int(change)]
        (directory / "runs" / f"run_{i:02d}.json").write_text(json.dumps(row))


def test_comparison_reports_first_twenty_differences_in_case_seed_order(tmp_path):
    left, right = tmp_path / "before", tmp_path / "after"
    _multi_seed_batch(left, list(range(25)))
    _multi_seed_batch(right, list(reversed(range(25))), change=True)
    report = compare_batches(left, right)
    assert report["compared_runs"] == report["difference_count"] == 25
    assert report["first_differences"] == [
        {"case": "left", "seed": seed, "path": ["result", "offsets", 0]} for seed in range(20)
    ]


@pytest.mark.parametrize("field", ["source_sha256", "seed"])
def test_out_of_order_record_is_revalidated_when_read_again(tmp_path, monkeypatch, field):
    left, right = tmp_path / "before", tmp_path / "after"
    _multi_seed_batch(left, [1, 2])
    _multi_seed_batch(right, [2, 1])
    read = compare_benchmarks._read_json

    def replace_pending_file(path):
        if path == right / "runs/run_01.json":
            pending = right / "runs/run_00.json"
            pending.write_text(json.dumps({**read(pending), field: 3}))
        return read(path)

    monkeypatch.setattr(compare_benchmarks, "_read_json", replace_pending_file)
    with pytest.raises(ValueError, match="Mixed source|Changed case/seed"):
        compare_batches(left, right)


@pytest.mark.parametrize("malformed,expected_status", [(False, 1), (True, 2)])
def test_cli_returns_failure_and_keeps_diagnostics_reviewable(tmp_path, malformed, expected_status):
    baseline, candidate = tmp_path / "before", tmp_path / "after"
    _batch(baseline, "old")
    row = _batch(candidate, "new")
    row["result"]["offsets"] = [float("nan") if malformed else 0.02]
    (candidate / "runs/left.json").write_text(json.dumps(row))
    output = tmp_path / "comparison.json"
    process = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts/compare_benchmarks.py"),
            str(baseline),
            str(candidate),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
    )
    assert process.returncode == expected_status
    assert "Traceback" not in process.stderr
    if not malformed:
        report = json.loads(output.read_text())
        assert not report["passed"]
        assert report["first_differences"][0]["path"] == ["result", "offsets", 0]
