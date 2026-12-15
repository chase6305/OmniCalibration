import copy
import hashlib
import json
import sys

import pytest

from scripts import benchmark, merge_benchmarks
from scripts.benchmark import verify_resume_inputs


@pytest.mark.parametrize(
    "changed",
    ["config", "urdf", "mesh", "plan", "backend", "binary", "settings", "record", "duplicate"],
)
def test_changed_inputs_cannot_reuse_a_frozen_batch(tmp_path, changed):
    assets = tmp_path / "asset"
    assets.mkdir()
    urdf, mesh = assets / "robot.urdf", assets / "mesh.glb"
    urdf.write_bytes(b"original URDF")
    mesh.write_bytes(b"original mesh")
    configs = tmp_path / "configs"
    configs.mkdir()
    config = configs / "model.json"
    config.write_text(json.dumps({"asset_root": "asset", "urdf": "robot.urdf"}))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    plan = {"seeds": [7], "cases": [{"id": "one", "config": "configs/model.json"}]}
    previous = {
        "source_sha256": "source",
        "plan": copy.deepcopy(plan),
        "seeds": [7],
        "environment": {"test": "environment"},
        "input_configs": {
            "configs/model.json": {
                "sha256": digest(config),
                "asset_root": str(assets),
                "urdf_sha256": digest(urdf),
            }
        },
    }
    output = tmp_path / "batch"
    (output / "runs").mkdir(parents=True)
    (output / "runs" / "one.json").write_text(
        json.dumps(
            {
                "case": "one",
                "seed": 7,
                "source_sha256": "source",
                "config_sha256": digest(config),
                "settings": {},
                "result": {"mesh_sources": [{"path": str(mesh), "sha256": digest(mesh)}]},
            }
        )
    )
    args = [output, previous, plan, [7], "source", previous["environment"], tmp_path]
    run = output / "runs" / "one.json"
    assert verify_resume_inputs(*args) == {("one", 7): run}
    backend = {"name": "native", "binary_sha256": "first"}
    previous["triangle_backend"] = backend.copy()
    verify_resume_inputs(*args, backend=backend)
    if changed == "backend":
        backend = {"name": "rtree"}
    elif changed == "binary":
        backend["binary_sha256"] = "rebuilt"
    elif changed == "plan":
        plan["purpose"] = "changed experiment"
    elif changed in ("settings", "record"):
        update = {"settings": {"frames_count": 14}} if changed == "settings" else {"seed": 8}
        run.write_text(json.dumps({**json.loads(run.read_text()), **update}))
    elif changed == "duplicate":
        run.with_name("one__seed_7.json").write_bytes(run.read_bytes())
    else:
        path = {"config": config, "urdf": urdf, "mesh": mesh}[changed]
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs|Unexpected or duplicate"):
        verify_resume_inputs(*args, backend=backend)


def test_resume_merged_shards_only_runs_missing_cases_and_preserves_errors(monkeypatch, tmp_path):
    (tmp_path / "robot.urdf").write_text("<robot/>")
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"asset_root": str(tmp_path), "urdf": "robot.urdf"}))
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "seeds": [7, 8],
                "defaults": {"frames_count": 3},
                "cases": [
                    {"id": "one", "config": str(config)},
                    {"id": "two", "config": str(config), "settings": {"frames_count": 4}},
                ],
            }
        )
    )
    fits = []

    def run(path, *, seed, frames_count, **options):
        fits.append((seed, frames_count))
        raise RuntimeError("recorded failure")

    def batch(output, *flags):
        args = ["benchmark", "--plan", str(plan), "--output", str(output), *flags]
        monkeypatch.setattr(sys, "argv", args)
        with pytest.raises(SystemExit) as failure:
            benchmark.main()
        assert failure.value.code == 1

    monkeypatch.setattr(benchmark, "run_asset_demo", run)
    parts = [tmp_path / "a", tmp_path / "b"]
    for seed, part in zip((7, 8), parts, strict=True):
        batch(part, "--case", "one", "--seeds", str(seed), "--render-cache-mib", str(seed))
    joined = tmp_path / "joined"
    monkeypatch.setattr(sys, "argv", ["merge", *map(str, parts), "--output", str(joined)])
    merge_benchmarks.main()
    saved = {p: p.read_bytes() for p in (joined / "runs").glob("*.json")}
    assert len(saved) == 2
    batch(joined, "--resume")
    writes = []
    write_json = benchmark.write_json

    def record_writes(path, data):
        writes.append(path.name)
        assert "input_configs" in data
        write_json(path, data)

    monkeypatch.setattr(benchmark, "write_json", record_writes)
    batch(joined, "--resume")
    assert writes == ["manifest.json", "summary.json"]
    assert fits == [(7, 3), (8, 3), (7, 4), (8, 4)]
    assert len(list((joined / "runs").glob("*.json"))) == 4
    assert all(path.read_bytes() == contents for path, contents in saved.items())
    summary = json.loads((joined / "summary.json").read_text())
    assert summary["completed_runs"] == summary["planned_runs"] == 4
    assert summary["render_cache_limits_mib"] == [0, 7, 8]
    assert summary["merged_from"] == [str(path) for path in parts]
