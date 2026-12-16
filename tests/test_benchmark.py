import copy
import gc
import hashlib
import json
import math
import sys
import weakref
from pathlib import Path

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


def test_model_seed_order_respects_anchors_postures_and_seed_order():
    cases = [
        {"config": "arm", "id": "base"},
        {"config": "other", "id": "other"},
        {"config": "arm", "id": "reaching", "settings": {"posture_mode": "reaching"}},
        {"config": "arm", "id": "anchor", "settings": {"include_anchor": True}},
        {"config": "arm", "id": "noise", "settings": {"include_anchor": False}},
    ]
    plan = {"cases": cases, "defaults": {"include_anchor": False}}
    original = copy.deepcopy(plan)
    seeds = [5, 2]
    trials = benchmark._trials(plan, cases, seeds, "model-seed")
    assert [(case["id"], seed) for case, seed in trials] == [
        ("base", 5), ("noise", 5), ("reaching", 5),
        ("base", 2), ("noise", 2), ("reaching", 2),
        ("other", 5), ("other", 2), ("anchor", 5), ("anchor", 2),
    ]
    assert list(benchmark._trials(plan, cases, seeds, "plan")) == [
        (case, seed) for case in cases for seed in seeds
    ]
    assert plan == original


@pytest.fixture
def ordered_batch(tmp_path, monkeypatch):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot/>")
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"asset_root": str(tmp_path), "urdf": urdf.name}))
    cases = [
        {"id": "base", "config": str(config)},
        {"id": "unanchored", "config": str(config), "settings": {"include_anchor": False}},
        {"id": "noisy", "config": str(config), "settings": {"noise_m": 0.2}},
    ]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"seeds": [3, 1, 2], "cases": cases}))
    calls = []

    def fit(path, *, seed, noise_m=0, include_anchor=True, **options):
        calls.append((seed, noise_m, include_anchor))
        return {
            "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
            "joint_names": ["j"],
            "diagnostics": {"parameters": 1, "rank": 1, "sigma": [1]},
            "success": True,
            "icp_converged": True,
            "max_joint_error_deg": seed / 100 + noise_m,
            # The mean exposes any change in the summation order.
            "depth_scale_error_ppm": {3: 1e16, 1: -1e16, 2: 1.0}[seed],
            "joint_error_deg": [seed / 100 + noise_m],
            "proposal": {"parameters": [{"decision": "propose"}]},
        }

    monkeypatch.setattr(benchmark, "run_asset_demo", fit)
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: 0.0)

    def batch(output, *flags):
        args = ["benchmark", "--plan", str(plan), "--output", str(output), *flags]
        monkeypatch.setattr(sys, "argv", args)
        benchmark.main()
        return json.loads((output / "summary.json").read_text())

    return batch, calls


def test_grouped_batch_keeps_checkpoint_keys_and_plan_summary_order(tmp_path, ordered_batch):
    batch, calls = ordered_batch
    baseline, grouped = tmp_path / "baseline", tmp_path / "grouped"
    reference = batch(baseline)
    calls.clear()
    result = batch(grouped, "--order", "model-seed")
    assert calls[:4] == [(3, 0, True), (3, 0.2, True), (1, 0, True), (1, 0.2, True)]
    assert result["groups"] == reference["groups"]
    assert list(result["groups"]) == ["base", "unanchored", "noisy"]
    assert result["run_orders"] == ["model-seed"]
    saved = {p.name: p.read_bytes() for p in (baseline / "runs").glob("*.json")}
    assert len(saved) == 9
    assert {p.name: p.read_bytes() for p in (grouped / "runs").glob("*.json")} == saved
    next((grouped / "runs").glob("noisy__seed_1__*.json")).unlink()
    calls.clear()
    resumed = batch(grouped, "--resume")
    assert calls == [(1, 0.2, True)]
    assert resumed["groups"] == reference["groups"]
    assert resumed["run_orders"] == ["model-seed", "plan"]


def test_summary_follows_manifest_instead_of_file_order(tmp_path, monkeypatch, ordered_batch):
    batch, calls = ordered_batch
    grouped = tmp_path / "grouped"
    result = batch(grouped, "--order", "model-seed")
    calls.clear()
    assert result["groups"]["base"]["depth_scale_error_ppm"]["mean"] == 1 / 3
    paths = sorted((grouped / "runs").glob("*.json"))
    with monkeypatch.context() as patch:
        patch.setattr(Path, "glob", lambda *args: iter(paths))
        restored = batch(grouped, "--summarize-only")
    assert restored == result
    assert list(restored["groups"]) == list(result["groups"])
    duplicate = grouped / "runs" / "duplicate.json"
    duplicate.write_bytes(paths[0].read_bytes())
    with pytest.raises(SystemExit, match="duplicate checkpoint"):
        batch(grouped, "--summarize-only")
    assert json.loads((grouped / "summary.json").read_text()) == result
    assert not calls


def test_merged_summary_follows_the_merged_seed_order(tmp_path, monkeypatch, ordered_batch):
    batch, _ = ordered_batch
    # Merging sorts the union of seeds. Directory and filename order should
    # not affect the result of reducing that manifest.
    first, second, joined = tmp_path / "a", tmp_path / "b", tmp_path / "joined"
    batch(first, "--seeds", "3")
    batch(second, "--seeds", "1", "2")
    monkeypatch.setattr(sys, "argv", ["merge", str(first), str(second), "--output", str(joined)])
    merge_benchmarks.main()
    merged = json.loads((joined / "summary.json").read_text())
    assert merged["seeds"] == [1, 2, 3]
    assert merged["groups"]["base"]["depth_scale_error_ppm"]["mean"] == 0
    assert list(merged["groups"]) == ["base", "unanchored", "noisy"]
    assert batch(joined, "--summarize-only") == merged


@pytest.mark.parametrize("duplicate", ["case", "seed"])
def test_duplicate_keys_fail_before_writing_a_batch(tmp_path, ordered_batch, duplicate):
    batch, calls = ordered_batch
    plan = tmp_path / "plan.json"
    flags = []
    if duplicate == "case":
        document = json.loads(plan.read_text())
        document["cases"][1]["id"] = "base"
        plan.write_text(json.dumps(document))
    else:
        flags = ["--seeds", "1", "2", "1"]
    output = tmp_path / "invalid"
    with pytest.raises(SystemExit, match="Duplicate case IDs or seeds"):
        batch(output, *flags)
    assert not output.exists() and not calls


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
        flags = ["--reuse-model", "--order", "model-seed"] if seed == 7 else []
        batch(part, "--case", "one", "--seeds", str(seed), "--render-cache-mib", str(seed), *flags)
    # Older manifests implicitly used plan order.
    legacy = parts[1] / "manifest.json"
    contents = json.loads(legacy.read_text())
    del contents["run_orders"]
    legacy.write_text(json.dumps(contents))
    joined = tmp_path / "joined"
    monkeypatch.setattr(sys, "argv", ["merge", *map(str, parts), "--output", str(joined)])
    merge_benchmarks.main()
    assert json.loads((joined / "manifest.json").read_text())["run_orders"] == ["model-seed", "plan"]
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
    assert summary["model_reuse_modes"] == [False, True]
    assert summary["merged_from"] == [str(path) for path in parts]

    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(joined), "--summarize-only"])
    benchmark.main()
    assert json.loads((joined / "summary.json").read_text()) == summary

    batch(joined, "--resume", "--case", "two")
    subset = json.loads((joined / "summary.json").read_text())
    assert subset["groups"] == {"two": summary["groups"]["two"]}
    assert len(fits) == 4


def test_resume_reads_each_checkpoint_once_and_keeps_plan_order(monkeypatch, tmp_path):
    urdf = tmp_path / "model.urdf"
    urdf.write_text("<robot/>")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"asset_root": str(tmp_path), "urdf": urdf.name}))
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps({"seeds": [3, 1, 2], "cases": [{"id": "arm", "config": str(config)}]})
    )
    output = tmp_path / "batch"
    runs = output / "runs"
    fits = []
    caches = []

    def fit(path, *, seed, **kwargs):
        fits.append(seed)
        caches.append(kwargs["model_cache"])
        return {
            "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
            "joint_names": ["j"],
            "diagnostics": {"parameters": 1, "rank": 1, "sigma": [1]},
            "success": True,
            "icp_converged": True,
            "max_joint_error_deg": seed / 100,
            "joint_error_deg": [seed / 100],
            "proposal": {"parameters": [{"decision": "propose"}]},
        }

    args = ["benchmark", "--plan", str(plan), "--output", str(output)]
    monkeypatch.setattr(benchmark, "run_asset_demo", fit)
    monkeypatch.setattr(sys, "argv", [*args, "--reuse-model"])
    benchmark.main()
    assert isinstance(caches[0], benchmark.ModelCache)
    assert caches[0] is caches[1] is caches[2]
    next(runs.glob("*__seed_1__*.json")).unlink()
    cached = sorted(runs.glob("*.json"))
    reads, summaries = [], []
    glob, read, write = Path.glob, Path.read_text, benchmark.write_json

    def read_once(path, *args, **kwargs):
        if path.parent == runs:
            reads.append(path)
        return read(path, *args, **kwargs)

    def capture(path, data):
        if path.name == "summary.json":
            summaries.append(data["groups"]["arm"])
        write(path, data)

    def verify_out_of_order(path, pattern):
        # Verify 2 before 3. The intermediate report must include 3 and 1 only.
        return iter(cached) if path == runs else glob(path, pattern)

    monkeypatch.setattr(Path, "glob", verify_out_of_order)
    monkeypatch.setattr(Path, "read_text", read_once)
    monkeypatch.setattr(benchmark, "write_json", capture)
    monkeypatch.setattr(sys, "argv", [*args, "--resume"])
    benchmark.main()
    assert reads == cached
    assert fits == [3, 1, 2, 1]
    assert caches[-1] is None
    assert json.loads((output / "manifest.json").read_text())["model_reuse_modes"] == [False, True]
    assert [s["runs"] for s in summaries] == [2, 3]
    assert summaries[0]["max_joint_error_deg"]["mean"] == pytest.approx(0.02)
    assert summaries[1]["max_joint_error_deg"]["median"] == pytest.approx(0.02)


def test_streaming_statistics_preserve_sparse_metrics_counts_and_order():
    fit = {
        "success": True,
        "icp_converged": True,
        "diagnostics": {"parameters": 3, "rank": 3, "sigma": [math.radians(0.05), 0, 1]},
        "joint_names": ["one", "two"],
        "proposal": {
            "parameters": [{"decision": "propose"}, {"decision": "propose"}, {"decision": "skip"}]
        },
        "joint_error_deg": [0.05, 0.1],
        "max_joint_error_deg": 0.1,
    }
    deficient = {
        **fit,
        "icp_converged": False,
        "diagnostics": {"parameters": 3, "rank": 2, "sigma": None},
        "proposal": {"parameters": [{"decision": "skip"}, {"decision": "propose"}]},
        "joint_error_deg": [-0.3, 0.1],
        "max_joint_error_deg": 0.3,
        "depth_scale": 1.01,
    }
    records = [
        {"case": "a", "result": fit},
        {"case": "b", "error": {"message": "failed"}},
        {"case": "a", "result": deficient},
        {"case": "a", "result": {**fit, "joint_error_deg": [0.1, 0]}},
    ]
    stats = benchmark.BatchSummary()
    stats.add(records[0])
    first = stats.groups()
    assert first["a"]["marginal_95pct_coverage"] == 1
    assert not stats.failed and stats.total == 1
    stats.add(records[1])
    partial = stats.groups()
    assert partial["a"] is first["a"]
    for row in records[2:]:
        stats.add(row)
    groups = stats.groups()
    assert stats.failed and stats.total == 4
    assert first["a"]["runs"] == 1 and groups["b"] is partial["b"]
    assert groups["b"]["runs"] == 1 and groups["b"]["completed"] == 0
    assert "max_joint_error_deg" not in groups["b"]
    assert groups["a"] == {
        "runs": 3,
        "completed": 3,
        "solver_successes": 3,
        "converged": 2,
        "full_rank": 2,
        "accepted": 2,
        "within_0p1deg_reference": 2,
        "marginal_95pct_coverage": 0.5,
        "rms_standardized_error": pytest.approx(math.sqrt(2.5)),
        "max_joint_error_deg": pytest.approx(
            {"mean": 0.5 / 3, "median": 0.1, "p95": 0.28, "max": 0.3}
        ),
        "depth_scale": dict.fromkeys(["mean", "median", "p95", "max"], 1.01),
    }
    assert benchmark.summarize(iter(records)) == groups


def test_summary_releases_raw_records_before_the_next_case():
    class Payload:
        pass

    summary = benchmark.BatchSummary()
    payload = Payload()
    reference = weakref.ref(payload)
    summary.add({"case": "a", "error": {"traceback": payload}})
    sample = benchmark._CaseSummary.sample(
        {
            "result": {
                "history": [payload],
                "diagnostics": {"parameters": 1, "rank": 0, "covariance": payload},
                "joint_names": ["j"],
                "success": True,
                "icp_converged": False,
                "max_joint_error_deg": 0.25,
                "proposal": {"parameters": [{"decision": "skip"}]},
            }
        }
    )
    del payload
    gc.collect()
    assert reference() is None
    summary.add_sample("a", sample)
    assert summary.groups()["a"]["max_joint_error_deg"]["max"] == 0.25


def test_merge_reuses_verified_bytes_and_normalizes_legacy_json(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "merged"
    (source / "source_snapshots" / "hash").mkdir(parents=True)
    runs = source / "runs"
    runs.mkdir()
    manifest = {"source_sha256": "hash", "plan": {"cases": [{"id": "arm"}]}, "seeds": [7, 8]}
    (source / "manifest.json").write_text(json.dumps(manifest))
    row = {"case": "arm", "seed": 7, "source_sha256": "hash", "settings": {}, "error": "失败"}
    first = runs / "one.json"
    original = json.dumps(row, ensure_ascii=False).encode() + b"\r\n"
    first.write_bytes(original)
    legacy = json.dumps({**row, "seed": 8}).removesuffix("}")
    (runs / "two.json").write_text(
        legacy + ', "extra": [NaN, -Infinity, 1e999], "key": 1, "key": 2}'
    )
    add = benchmark.CheckpointSamples.add

    def replace_after_validation(summary, record):
        add(summary, record)
        if record["seed"] == 7:
            first.write_text("{}")

    monkeypatch.setattr(benchmark.CheckpointSamples, "add", replace_after_validation)
    monkeypatch.setattr(sys, "argv", ["merge", str(source), "--output", str(target)])
    merge_benchmarks.main()
    assert first.read_text() == "{}"
    assert (target / "runs/arm__seed_7.json").read_bytes() == original
    normalized = (target / "runs/arm__seed_8.json").read_text()
    assert merge_benchmarks.loads_strict(normalized) == {
        **row, "seed": 8, "extra": [None, None, None], "key": 2,
    }
    assert json.loads((target / "summary.json").read_text())["completed_runs"] == 2


def test_failed_merge_write_keeps_the_last_checkpoint(tmp_path, monkeypatch):
    target = tmp_path / "saved.json"
    target.write_bytes(b'{"seed": 7}')

    def fail_replace(temporary, destination):
        assert temporary.parent == tmp_path and destination == target
        assert temporary.read_bytes() == b'{"seed": 8}'
        raise OSError("interrupted")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="interrupted"):
        merge_benchmarks._publish_checkpoint(target, {"seed": 8}, b'{"seed": 8}')
    assert target.read_bytes() == b'{"seed": 7}'
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("different", ["environment", "backend", "binary"])
def test_merge_requires_consistent_provenance_before_writing(tmp_path, monkeypatch, different):
    manifest = {
        "source_sha256": "source",
        "plan": {"cases": []},
        "triangle_backend": {"name": "native", "binary_sha256": "first"},
        "environment": {"numpy": "1.26.4"},
    }
    parts = [tmp_path / "first", tmp_path / "second"]
    for part in parts:
        part.mkdir()
    (parts[0] / "manifest.json").write_text(json.dumps(manifest))
    if different == "environment":
        manifest["environment"]["numpy"] = "2.2.6"
    elif different == "backend":
        manifest["triangle_backend"] = {"name": "rtree"}
    else:
        manifest["triangle_backend"]["binary_sha256"] = "second"
    (parts[1] / "manifest.json").write_text(json.dumps(manifest))
    target = tmp_path / "merged"
    monkeypatch.setattr(sys, "argv", ["merge", *map(str, parts), "--output", str(target)])
    with pytest.raises(SystemExit, match="environment|triangle backend"):
        merge_benchmarks.main()
    assert not target.exists()
