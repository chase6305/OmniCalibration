import json
import subprocess
import sys
from pathlib import Path

import pytest

from omnicalib.reporting import file_sha256, source_fingerprint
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


def test_trial_digest_preserves_paths_hashes_and_nested_values(tmp_path):
    def trial(root, filename="a.glb", digest="mesh", nested=1):
        row = {
            "source_sha256": "source",
            "case": "arm",
            "seed": 1,
            "result": {
                "urdf": str(root / "robot.urdf"),
                "mesh_sources": [{"path": str(root / filename), "sha256": digest}],
                "history": [{"elapsed_s": nested}],
                "elapsed_s": 1,
                "render_seconds": 2,
            },
        }
        original = json.dumps(row)
        value = audit_results._trial_digest(row, root)
        assert json.dumps(row) == original
        return value

    expected = trial(tmp_path)
    assert trial(tmp_path / "other") == expected
    assert trial(tmp_path, filename="nested/a.glb") != expected
    assert trial(tmp_path, digest="changed") != expected
    assert trial(tmp_path, nested=True) != expected
    with pytest.raises(ValueError):
        trial(tmp_path, filename="../outside.glb")


def test_digest_requires_complete_audited_results_and_preserves_previous_output(
    tmp_path, monkeypatch,
):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.py").write_text("# implementation")
    fingerprint = source_fingerprint(model)
    snapshot = tmp_path / "source_snapshots" / fingerprint
    configs = snapshot / "input_configs"
    configs.mkdir(parents=True)
    model.rename(snapshot / "omnicalib")
    urdf = tmp_path / "robot.urdf"
    urdf.write_bytes(b"<robot/>")
    config = configs / "config.json"
    config.write_text("{}")
    config_hash = file_sha256(config)
    config.rename(configs / f"{config_hash}.json")
    manifest = {
        "source_sha256": fingerprint,
        "seeds": [7],
        "plan": {"cases": [{"id": "arm", "config": "cfg"}]},
        "environment": {"python": "3.10"},
        "input_configs": {
            "cfg": {
                "sha256": config_hash,
                "urdf_sha256": file_sha256(urdf),
                "asset_root": str(tmp_path),
            }
        },
    }
    run = tmp_path / "runs" / "one.json"
    run.parent.mkdir()
    row = {
        "source_sha256": fingerprint, "case": "arm", "seed": 7,
        "config_sha256": config_hash, "settings": {},
        "result": {
            "urdf": str(urdf), "urdf_sha256": file_sha256(urdf), "mesh_sources": [],
            "joint_names": ["j"], "estimate_camera": False, "max_joint_error_deg": 0.2,
            "diagnostics": {"rank": 0, "parameters": 1, "sigma": [None], "covariance": None},
            "correspondences": 0, "point_to_plane_rms_mm": 0, "icp_converged": False,
            "residual_profile": {"overall": {"count": 0, "rms_mm": 0}, "frames": [], "links": {}},
            "proposal": {
                "block_supported": False, "block_reasons": ["rank_deficient"],
                "parameters": [{"decision": "retain"}],
            },
        },
    }
    output = tmp_path / "audit.json"

    def audit(*options):
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        run.write_text(json.dumps(row))
        monkeypatch.setattr(sys, "argv", ["audit", str(tmp_path), *options])
        audit_results.main()
        return read_json(output)

    assert "results_sha256" not in audit()
    digest = audit("--digest")["results_sha256"]
    row["result"].update(elapsed_s=5, render_seconds=3)
    assert audit("--expect-digest", digest)["results_sha256"] == digest
    previous = output.read_bytes()
    row["result"]["max_joint_error_deg"] = 0.25
    with pytest.raises(AssertionError, match="digest mismatch"):
        audit("--expect-digest", digest)
    row["result"]["max_joint_error_deg"] = 0.2
    manifest["environment"]["python"] = "3.12"
    with pytest.raises(AssertionError, match="digest mismatch"):
        audit("--expect-digest", digest)
    with pytest.raises(SystemExit):
        audit("--allow-incomplete", "--digest")
    row.pop("result")
    row["error"] = "recorded failure"
    with pytest.raises(AssertionError, match="completed trials"):
        audit("--digest")
    assert output.read_bytes() == previous
