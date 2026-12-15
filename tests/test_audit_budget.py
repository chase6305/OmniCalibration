import json
import subprocess
import sys
from pathlib import Path

import pytest

from omnicalib.reporting import source_fingerprint
from scripts import audit_results
from scripts.audit_results import audit_continuations, read_json


def test_nested_over_budget_continuation_cannot_pass_audit():
    trace = {"used": True, "converged": False, "continuation_history": [{}, {}]}
    record = {"primary_initialization": {"local_continuation": trace}}
    with pytest.raises(AssertionError, match="exceeded budget"):
        audit_continuations(record, 1)
    assert audit_continuations(record, 2) == 1
    error = {
        "local_continuation": {"used": True, "converged": False, "error": "association failure"}
    }
    assert audit_continuations(error, 1) == 1


@pytest.mark.parametrize(
    "payload",
    [
        '{"proposal":{"block_supported":false,"block_supported":true}}',
        '{"measurement":1e999}',
        '{"measurement":NaN}',
    ],
)
def test_audit_rejects_ambiguous_or_nonfinite_json_with_filename(tmp_path, payload):
    path = tmp_path / "trial.json"
    path.write_text(payload)
    with pytest.raises(ValueError, match="trial.json"):
        read_json(path)


@pytest.mark.parametrize("seeds,problem", [([7], "Missing 1"), ([7, 7], "Duplicate case or seed")])
def test_audit_still_checks_manifest_in_optimized_python(tmp_path, seeds, problem):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.py").write_text("# frozen model")
    digest = source_fingerprint(source)
    snapshot = tmp_path / "source_snapshots" / digest
    snapshot.mkdir(parents=True)
    source.rename(snapshot / "omnicalib")
    manifest = {
        "source_sha256": digest,
        "input_configs": {},
        "plan": {"cases": [{"id": "left"}]},
        "seeds": seeds,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "audit.json"
    output.write_text("previous audit")
    run = subprocess.run(
        [sys.executable, "-O", "-m", "scripts.audit_results", str(tmp_path)],
        cwd=Path(audit_results.__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert run.returncode and problem in run.stderr
    assert output.read_text() == "previous audit"
