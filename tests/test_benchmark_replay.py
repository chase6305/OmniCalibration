import importlib.machinery
import io
import json
import tarfile
from pathlib import Path

import pytest

from omnicalib import proximity
from omnicalib.reporting import source_fingerprint
from scripts import benchmark_proximity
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
