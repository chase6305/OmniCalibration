"""Geometry reuse must preserve areas, normal conventions and independent sampling."""

import json

import numpy as np
import pytest

from omnicalib import assets
from omnicalib.dataset import load_dataset
from omnicalib.geometry import inverse, transform_points

trimesh = pytest.importorskip("trimesh")


def arm_fixture(root):
    mesh = trimesh.creation.box(extents=[0.3, 0.1, 0.2])
    mesh.apply_translation([0.3, 0, 0])
    mesh.export(root / "arm.stl")
    urdf = root / "arm.urdf"
    urdf.write_text("""<robot name="one">
      <link name="base"/>
      <link name="arm"><visual><geometry><mesh filename="arm.stl"/></geometry></visual></link>
      <joint name="j" type="revolute">
        <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
      </joint>
    </robot>""")
    path = root / "config.json"
    path.write_text(
        json.dumps(
            {
                "name": "test",
                "mode": "single",
                "asset_root": str(root),
                "urdf": urdf.name,
                "joint_names": ["j"],
                "surface_links": ["arm"],
                "synthetic_camera_translation": [0, 0, -1],
            }
        )
    )
    return path


def test_single_mesh_recomputes_normals_from_geometry(tmp_path, monkeypatch):
    _, urdf, _ = assets.load_asset_config(arm_fixture(tmp_path))
    mesh = trimesh.load(tmp_path / "arm.stl", force="mesh", process=False)
    expected = mesh.face_normals.copy()
    mesh._cache["face_normals"] = -expected
    monkeypatch.setattr(trimesh, "load", lambda *a, **kw: mesh)
    (surface,), _ = assets.sample_urdf_surfaces(urdf, ["arm"])
    np.testing.assert_array_equal(surface.mesh.face_normals, expected)


def test_independent_observations_use_second_stream_without_reloading(tmp_path, monkeypatch):
    config = arm_fixture(tmp_path)
    _, urdf, robot = assets.load_asset_config(config)
    seed, count, scale = 79, 173, 1.003
    (reference,), _ = assets.sample_urdf_surfaces(urdf, ["arm"], count, seed + 100003)
    original = trimesh.load
    calls = []

    def load(path, **options):
        calls.append(path)
        return original(path, **options)

    monkeypatch.setattr(trimesh, "load", load)
    dataset_path = tmp_path / "data.npz"
    assets.run_asset_demo(
        config,
        seed=seed,
        frames_count=3,
        samples_per_link=129,
        independent_sampling=True,
        observation_samples=count,
        observation_mesh_scale=scale,
        estimate_camera=False,
        dataset_path=dataset_path,
    )
    assert calls == [tmp_path / "arm.stl"]
    dataset = load_dataset(dataset_path, include_truth=True)
    camera = np.asarray(dataset.truth["camera_transform"])
    positions = dataset.truth["actual_joint_positions"]
    for frame, q in zip(dataset.frames, positions, strict=True):
        points = transform_points(robot.fk(q)["arm"], reference.points * scale)
        np.testing.assert_array_equal(
            frame.points_camera, transform_points(inverse(camera), points)
        )


def test_transient_mesh_cache_released_even_after_fit_error(tmp_path, monkeypatch):
    _, urdf, robot = assets.load_asset_config(arm_fixture(tmp_path))
    surfaces, _ = assets.sample_urdf_surfaces(urdf, ["arm"])
    mesh = surfaces[0].mesh
    original = np.asarray(mesh.triangles).copy()

    def fail(*args, **options):
        assert "area_faces" not in mesh._cache
        assert "triangles" in mesh._cache
        raise ValueError("interrupted fit")

    monkeypatch.setattr(assets, "calibrate_upper", fail)
    with pytest.raises(ValueError, match="interrupted fit"):
        assets._fit_asset_surfaces(robot, surfaces, [], np.eye(4), matching="triangle")
    assert "triangles" not in mesh._cache
    np.testing.assert_array_equal(mesh.triangles, original)
