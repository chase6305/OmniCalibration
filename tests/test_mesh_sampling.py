"""Geometry reuse must preserve areas, normal conventions and independent sampling."""

import gc
import json
import struct
import weakref

import numpy as np
import pytest

from omnicalib import assets
from omnicalib.dataset import load_dataset
from omnicalib.geometry import inverse, transform_points
from omnicalib.reporting import json_safe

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


@pytest.mark.parametrize("layout", ["one", "separate", "shared", "multiple_visuals"])
def test_fit_geometry_matches_public_sampling_in_source_order(tmp_path, layout):
    _, urdf, _ = assets.load_asset_config(arm_fixture(tmp_path))
    scene = trimesh.Scene()
    transform = trimesh.transformations.rotation_matrix(0.7, [1, 2, 3])
    transform[:3, 3] = [0.1, 0.2, -0.3]
    scene.add_geometry(
        trimesh.creation.box(), geom_name="box", node_name="original", transform=transform
    )
    other = trimesh.transformations.translation_matrix([1, -2, 3])
    if layout == "separate":
        scene.add_geometry(trimesh.creation.icosphere(subdivisions=1), transform=other)
    if layout == "shared":
        scene.graph.update(frame_to="instance", geometry="box", matrix=other)
    scene.export(str(tmp_path / "arm.glb"))
    filename = "arm.stl" if layout == "multiple_visuals" else "arm.glb"
    visual = f"""<visual><origin xyz="0.1 2 0" rpy="-0.3 0.7 1.1"/>
        <geometry><mesh filename="{filename}" scale="-1.5 0.5 1"/></geometry></visual>"""
    if layout == "multiple_visuals":
        # Older trimesh releases retain supplied STL normals on concatenation.
        visual += '<visual><geometry><mesh filename="arm.stl"/></geometry></visual>'
    urdf.write_text(f'<robot name="test"><link name="arm">{visual}</link></robot>')
    (expected,), sources = assets.sample_urdf_surfaces(urdf, ["arm"], 131, 42)
    (actual,), inputs = assets._load_surfaces(urdf, ["arm"], 131, 42)
    assert inputs == sources
    for key in ("vertices", "faces", "face_normals", "area_faces", "bounds"):
        np.testing.assert_array_equal(getattr(actual.mesh, key), getattr(expected.mesh, key))
    np.testing.assert_array_equal(actual.points, expected.points)
    np.testing.assert_array_equal(actual.normals, expected.normals)


@pytest.mark.parametrize("reuse", [False, True])
def test_private_mesh_storage_released_at_end_of_ownership(tmp_path, monkeypatch, reuse):
    config = arm_fixture(tmp_path)
    cache = assets.ModelCache() if reuse else None
    loaded = []

    def fail(robot, surfaces, *args, **options):
        mesh = surfaces[0].mesh
        assert len(mesh.faces) and len(mesh.vertices)
        assert "triangles_cross" not in mesh._cache
        loaded.append(mesh)
        raise ValueError("interrupted fit")

    monkeypatch.setattr(assets, "calibrate_upper", fail)
    with pytest.raises(ValueError, match="interrupted fit"):
        assets.run_asset_demo(config, frames_count=2, matching="triangle", model_cache=cache)
    (mesh,) = loaded
    if reuse:
        assert len(mesh.faces) and len(mesh.vertices)
        assert "area_faces" in mesh._cache
        cache.clear()
    # Keep the object alive to check cleanup independently of Python's GC.
    assert not len(mesh.faces) and not len(mesh.vertices)
    assert "triangles" not in mesh._cache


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


@pytest.mark.parametrize("rendered", [False, True])
def test_scale_copies_only_for_rendering_and_keeps_cached_geometry(tmp_path, monkeypatch, rendered):
    if rendered:
        pytest.importorskip("embreex")
    config = arm_fixture(tmp_path)
    _, urdf, _ = assets.load_asset_config(config)
    cache = assets.ModelCache()
    (surface,), _ = assets._load_surfaces(urdf, ["arm"], 100, 7, cache=cache)
    vertices = surface.mesh.vertices.copy()
    original = surface.mesh.copy
    copies = []

    def copy():
        copies.append(original())
        return copies[-1]

    monkeypatch.setattr(surface.mesh, "copy", copy)
    assets.run_asset_demo(
        config,
        frames_count=3,
        estimate_camera=False,
        observation_mesh_scale=1.01,
        model_cache=cache,
        rendered=rendered,
        camera_position=[0.3, -1.0, 0.2],
        camera_target=[0.3, 0, 0],
        outer_iterations=3,
    )
    assert cache.hits == 1
    np.testing.assert_array_equal(surface.mesh.vertices, vertices)
    assert len(copies) == int(rendered)
    if rendered:
        assert not len(copies[0].vertices) and not len(copies[0].faces)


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


def test_reuse_keeps_the_index_but_uses_new_draws_and_unmodified_sources(tmp_path):
    pytest.importorskip("rtree")
    config = arm_fixture(tmp_path)
    cache = assets.ModelCache()
    options = dict(
        frames_count=3,
        matching="triangle",
        independent_sampling=True,
        observation_mesh_scale=1.003,
        estimate_camera=False,
        outer_iterations=3,
    )
    first = assets.run_asset_demo(config, model_cache=cache, seed=5, **options)
    first["mesh_sources"][0]["sha256"] = "modified by caller"
    index = weakref.ref(cache._geometry[0][1])
    expected = assets.run_asset_demo(config, seed=9, samples_per_link=85, **options)
    actual = assets.run_asset_demo(
        config, seed=9, samples_per_link=85, model_cache=cache, **options
    )
    assert cache._geometry[0][1] is index()
    assert (cache.hits, cache.misses) == (1, 1)
    assert json_safe(actual) == json_safe(expected)
    cache.clear()
    gc.collect()
    assert index() is None


@pytest.mark.parametrize("change", ["urdf", "mesh", "symlink", "order"])
def test_model_cache_reloads_changed_inputs(tmp_path, change):
    arm_fixture(tmp_path)
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(
        urdf.read_text().replace(
            "</robot>",
            '<link name="other"><visual><geometry><mesh filename="arm.stl"/></geometry>'
            "</visual></link></robot>",
        )
    )
    mesh = tmp_path / "arm.stl"
    if change == "symlink":
        original = mesh.rename(tmp_path / "original.stl")
        mesh.symlink_to(original)
    links = ["arm", "other"]
    cache = assets.ModelCache()
    assets._load_surfaces(urdf, links, 10, 2, cache=cache)
    if change == "urdf":
        urdf.write_text(urdf.read_text().replace("<visual>", '<visual><origin xyz="0 0 1"/>'))
    elif change == "mesh":
        trimesh.creation.box().export(mesh)
    elif change == "symlink":
        alternate = tmp_path / "alternate.stl"
        alternate.write_bytes(mesh.read_bytes())
        mesh.unlink()
        mesh.symlink_to(alternate)
    else:
        links.reverse()
    actual, sources = assets._load_surfaces(urdf, links, 10, 2, cache=cache)
    expected, fresh_sources = assets.sample_urdf_surfaces(urdf, links, 10, 2)
    assert (cache.hits, cache.misses) == (0, 2)
    assert sources == fresh_sources
    for surface, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(surface.points, reference.points)
        np.testing.assert_array_equal(surface.normals, reference.normals)


def test_external_resources_and_unrecognized_meshes_skip_reuse(tmp_path):
    path = tmp_path / "arm.glb"

    def check(header):
        data = json.dumps(header).encode()
        data += b" " * (-len(data) % 4)
        path.write_bytes(
            struct.pack("<4sIII4s", b"glTF", 2, 20 + len(data), len(data), b"JSON") + data
        )
        return assets._standalone_mesh(path)

    assert check({"buffers": [{"byteLength": 64}]})
    assert not check({"buffers": [{"uri": "arm.bin"}]})
    assert not check({"images": [{"uri": "arm.png"}]})
    assert not check({"extensionsUsed": ["unrecognized"]})
    path.write_bytes(b"truncated")
    assert not assets._standalone_mesh(path)
    arm_fixture(tmp_path)
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(urdf.read_text().replace("arm.stl", "arm.obj"))
    trimesh.creation.box().export(tmp_path / "arm.obj")
    cache = assets.ModelCache()
    for _ in range(2):
        assets._load_surfaces(urdf, ["arm"], 10, 2, cache=cache)
    assert cache.hits == 0 and not cache._geometry
