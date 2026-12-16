import json
import sys

import pytest

from scripts import write_validation_report


def test_validation_counts_every_run_but_lists_first_twenty_per_category(tmp_path, monkeypatch):
    snapshot = tmp_path / "source_snapshots/hash"
    snapshot.mkdir(parents=True)
    (snapshot / "pyproject.toml").write_text('version = "1.0"\n')
    summary = {
        "source_sha256": "hash",
        "groups": {},
        "completed_runs": 26,
        "planned_runs": 50,
        "seeds": list(range(25)),
        "plan": {"cases": [{"id": "arm"}, {"id": "gauge", "expected_observable": False}]},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    runs = tmp_path / "runs"
    runs.mkdir()
    for seed in reversed(range(24)):
        row = {
            "case": "arm",
            "seed": seed,
            "result": {
                "proposal": {
                    "block_supported": seed >= 21,
                    "block_reasons": [] if seed >= 21 else ["unstable"],
                },
                "max_joint_error_deg": 0.1 if seed < 2 else 0.2,
            },
        }
        (runs / f"{seed:02}.json").write_text(json.dumps(row))
    (runs / "gauge.json").write_text(
        '{"case":"gauge","seed":0,"result":{"proposal":{"block_supported":false}}}'
    )
    (runs / "error.json").write_text('{"case":"arm","seed":24,"error":"failed"}')
    output = tmp_path / "report.md"
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path), "--output", str(output)])
    write_validation_report.main()
    text = output.read_text()
    assert "24 次已完成估计中，3 次通过" in text
    assert "22 次最大关节误差超过" in text
    assert "21 次未通过接受条件，另有 1 次异常" in text
    details = [line for line in text.splitlines() if line.startswith("- `arm` / seed")]
    assert len(details) == 40
    assert "seed 0：unstable" in details[0] and "seed 19：unstable" in details[19]
    assert "seed 2：0.20000°，接受=False" in details[20]
    assert "seed 21：0.20000°，接受=True" in details[-1]


def test_plot_samples_filter_source_and_count_only_joint_decisions(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts import plot_benchmark

    (tmp_path / "manifest.json").write_text('{"source_sha256":"current"}')
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "stale.json").write_text('{"source_sha256":"older","result":{}}')
    (runs / "error.json").write_text('{"source_sha256":"current","error":"failed"}')
    result = {
        "joint_names": ["joint"],
        "diagnostics": {"rank": 2, "parameters": 3, "covariance": None},
        "success": True,
        "icp_converged": False,
        "proposal": {"parameters": [{"decision": "propose"}, {"decision": "skip"}]},
        "max_joint_error_deg": 0.12,
        "heldout_model_point_rms_mm": 0.25,
        "history": [{"iteration": 1}],
    }
    record = {"source_sha256": "current", "case": "arm", "result": result}
    (runs / "fit.json").write_text(json.dumps(record))
    assert plot_benchmark.read_runs(tmp_path)[1] == [record]
    _, rows = plot_benchmark.read_runs(tmp_path, project=plot_benchmark._plot_sample)
    assert rows == [
        (
            "arm",
            {
                "max_joint_error_deg": 0.12,
                "heldout_model_point_rms_mm": 0.25,
                "success": True,
                "icp_converged": False,
                "full_rank": False,
                "accepted": True,
            },
        )
    ]


def test_point_study_preserves_per_trial_means_and_includes_rejected_fits(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts import write_supplement_report

    study = tmp_path / "point_budget_complete"
    runs = study / "runs"
    runs.mkdir(parents=True)
    for seed, counts in enumerate(([1, 3], [6])):
        result = {
            "proposal": {"block_supported": bool(seed)},
            "diagnostics": {"rank": 2, "parameters": 2},
            "max_joint_error_deg": 0.05,
            "rms_joint_error_deg": 0.02,
            "history": [{}, {}],
            "elapsed_s": 0.75,
            "visibility": [{"used_points": value} for value in counts],
        }
        row = {"case": "arm", "seed": seed, "result": result}
        (runs / f"{seed}.json").write_text(json.dumps(row))
    rows, points = write_supplement_report._study_rows(study)
    assert points == {"arm": [2, 6]}
    assert [row["accepted"] for row in rows] == [False, True]
    assert all(row["iterations"] == 2 and "history" not in row for row in rows)
    (runs / "failed.json").write_text('{"error":"failed"}')
    with pytest.raises(AssertionError, match="Exceptional point_budget_complete"):
        write_supplement_report._study_rows(study)
