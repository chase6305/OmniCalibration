import importlib.machinery
import io
import json
import sys
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from omnicalib import proximity
from omnicalib.reporting import source_fingerprint
from scripts import benchmark_proximity, benchmark_reaching
from scripts.benchmark_proximity import baseline_module
from scripts.benchmark_replay import _replay_artifacts


def test_replay_attempts_preserve_previous_reports_and_input_provenance(tmp_path):
    output = tmp_path / "timing.json"
    output.write_text('{"previous_complete_result": true}\n')
    first_manifest = {"candidate_source_sha256": "first", "dataset_sha256": "same dataset"}
    first = _replay_artifacts(output, first_manifest)
    (first / "baseline_1.json").write_text('{"saved_before_interruption": true}\n')
    second_manifest = {**first_manifest, "candidate_source_sha256": "second"}
    second = _replay_artifacts(output, second_manifest)
    assert first != second
    assert json.loads((first / "manifest.json").read_text()) == first_manifest
    assert json.loads((second / "manifest.json").read_text()) == second_manifest
    assert json.loads((first / "baseline_1.json").read_text()) == {"saved_before_interruption": True}
    assert json.loads(output.read_text()) == {"previous_complete_result": True}


@pytest.fixture
def archived_source(monkeypatch):
    package = Path(proximity.__file__).parent
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as bundle:
        for pattern in ("*.py", "*.cpp"):
            for path in package.glob(pattern):
                bundle.add(path, arcname=f"omnicalib/{path.name}")
    monkeypatch.setattr(benchmark_proximity.subprocess, "check_output", lambda _: data.getvalue())
    return source_fingerprint(package)


def test_archived_source_requires_an_explicit_matching_binary(archived_source, tmp_path, monkeypatch):
    with baseline_module("revision") as (baseline, fingerprint):
        assert fingerprint == archived_source
        assert baseline.triangle_backend() == {"name": "rtree"}
    with pytest.raises(ValueError, match="importable"), baseline_module(
        "revision", tmp_path / "proximity.py"
    ):
        pytest.fail("Unrecognized extension name accepted")
    monkeypatch.setenv("OMNICALIB_DISABLE_NATIVE", "1")
    binary = tmp_path / ("_bvh" + importlib.machinery.EXTENSION_SUFFIXES[0])
    binary.touch()
    with pytest.raises(RuntimeError, match="did not load"), baseline_module("revision", binary):
        pytest.fail("Silent fallback after requesting a native baseline")


@pytest.mark.skipif(proximity._native is None, reason="requires a compiled extension")
def test_baseline_can_load_its_own_matching_binary(archived_source):
    binary = Path(proximity._native.__file__)
    with baseline_module("revision", binary) as (baseline, fingerprint):
        assert fingerprint == archived_source
        assert baseline.triangle_backend() == proximity.triangle_backend()
        assert Path(baseline._native.__file__) == Path(baseline.__file__).parent / binary.name
        assert Path(baseline._native.__file__) != binary


def test_reaching_benchmark_alternates_both_draws_and_checks_held_out_bytes(monkeypatch):
    calls = []
    baseline = SimpleNamespace(active_names=["q"], name="baseline")
    optimized = SimpleNamespace(active_names=["q"], name="optimized")

    def sample(robot, targets, count, seed):
        calls.append((robot.name, count, seed))
        return np.zeros((count, 1))

    samplers = {"baseline": (sample, baseline), "optimized": (sample, optimized)}
    monkeypatch.setattr(benchmark_reaching.gc, "collect", lambda: None)
    result = benchmark_reaching._measure(samplers, {}, [7, 8], 8)
    assert [p["seed"] for p in result["pairs"]] == [7, 8]
    assert calls == [
        (name, count, seed + delta)
        for seed, order in ((7, ["baseline", "optimized"]), (8, ["optimized", "baseline"]))
        for name in order
        for count, delta in ((8, 40009), (10, 40013))
    ]

    def changed(robot, targets, count, seed):
        result = sample(robot, targets, count, seed)
        if count == 10:
            result[-1, 0] = -0.0  # numerically equal but a different bit pattern
        return result

    samplers["optimized"] = (changed, optimized)
    with pytest.raises(ValueError, match="differ at seed 7"):
        benchmark_reaching._measure(samplers, {}, [7], 8)


def test_reaching_benchmark_keeps_previous_report_if_urdf_changes(monkeypatch, tmp_path):
    bench = benchmark_reaching
    root = Path(bench.__file__).resolve().parents[1]
    urdf = tmp_path / json.loads((root / "configs/marvin_dual.json").read_text())["urdf"]
    urdf.write_bytes(b"original")
    output = tmp_path / "report.json"
    output.write_bytes(b"previous")

    def git(args, **kwargs):
        return "revision" if args[1] == "rev-parse" else (root / args[2].split(":")[1]).read_bytes()

    def load(*args):
        return {}, urdf, SimpleNamespace(active_names=["joint"])

    def measure(*args):
        urdf.write_bytes(b"changed")
        return {}

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_reaching.py",
            "--baseline-ref",
            "HEAD",
            "--asset-root",
            str(tmp_path),
            "--output",
            str(output),
        ],
    )
    monkeypatch.setattr(bench.subprocess, "check_output", git)
    monkeypatch.setattr(bench, "baseline_module", lambda _: nullcontext((proximity, "snapshot")))
    monkeypatch.setattr(bench.assets, "load_asset_config", load)
    monkeypatch.setattr(bench.assets, "_reaching_targets", lambda *_: {})
    monkeypatch.setattr(bench, "_measure", measure)
    with pytest.raises(RuntimeError, match="inputs changed"):
        bench.main()
    assert output.read_bytes() == b"previous"
