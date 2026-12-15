import numpy as np
import pytest

from omnicalib.geometry import inverse, pose, so3_exp, transform_points
from omnicalib.kinematics import Joint, Robot
from omnicalib.render import (
    DepthImage,
    DepthNoise,
    Pinhole,
    RenderCache,
    corrupt_depth,
    depth_points,
    look_at,
    render_depth,
)
from omnicalib.upper import Surface


def test_pinhole_unprojects_pixel_centers():
    camera = Pinhole(3, 3, 2.0, 2.0, 1.0, 1.0)
    xyz = camera.unproject(np.full((3, 3), 2.0))
    np.testing.assert_allclose(xyz[1, 1], [0, 0, 2])
    np.testing.assert_allclose(xyz[0, 2], [1, -1, 2])


def test_look_at_camera_convention():
    camera = look_at([2.0, 0, 1.0], [0, 0, 1.0])
    np.testing.assert_allclose(camera[:3, :3].T @ camera[:3, :3], np.eye(3), atol=1e-12)
    assert np.linalg.det(camera[:3, :3]) > 0.999999
    np.testing.assert_allclose(camera[:3, 2], [-1, 0, 0])
    np.testing.assert_allclose(camera[:3, 1], [0, 0, -1])


@pytest.mark.parametrize("backend", ["embreex", "rtree"])
def test_nearest_surface_occludes_rear_plane(backend):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip(backend)
    robot = Robot("base", [])
    surfaces = []
    # Front plane covers center rays; larger rear plane covers the side rays.
    for size, z in ((0.7, 1.0), (4.0, 2.0)):
        mesh = trimesh.Trimesh(
            vertices=[[-size, -size, z], [size, -size, z], [size, size, z], [-size, size, z]],
            faces=[[0, 1, 2], [0, 2, 3]],
            process=False,
        )
        surfaces.append(
            Surface("base", np.asarray(mesh.vertices), np.tile([0, 0, 1.0], (4, 1)), mesh)
        )
    camera = Pinhole(5, 3, 2, 2, 2, 1)
    image = render_depth(robot, [], surfaces, pose(), camera, backend)
    assert image.depth[1, 2] == pytest.approx(1.0)
    assert image.depth[1, 0] == pytest.approx(2.0)
    assert image.link_ids[1, 2] == 0
    assert image.link_ids[1, 0] == 1
    np.testing.assert_array_equal(image.normals_camera[1, 2], [0, 0, 1])

    # The nearest hit occludes the rear plane even when clipped by the near plane.
    clipped = Pinhole(5, 3, 2, 2, 2, 1, near=1.1, far=2.1)
    image = render_depth(robot, [], surfaces, pose(), clipped, backend)
    assert np.isnan(image.depth[1, 2])
    assert image.link_ids[1, 2] == -1
    assert image.depth[1, 0] == pytest.approx(2.0)


@pytest.mark.parametrize("backend", ["embreex", "rtree"])
def test_all_rays_miss_and_a_single_pixel_hits_at_the_depth_limits(backend):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip(backend)
    robot = Robot("base", [])
    surface = Surface("base", [[0, 0, 0]], [[0, 0, 1]], trimesh.creation.box())
    camera = Pinhole(1, 1, 1, 1, 0, 0, near=1.0, far=2.0)
    empty = render_depth(robot, [], [surface], pose(translation=[0, 0, 2]), camera, backend)
    assert empty.depth.shape == empty.link_ids.shape == (1, 1)
    assert empty.normals_camera.shape == (1, 1, 3)
    assert np.isnan(empty.depth).all() and np.isnan(empty.normals_camera).all()
    assert (empty.link_ids == -1).all()
    for depth in (camera.near, camera.far):
        view = pose(translation=[0, 0, -0.5 - depth])
        image = render_depth(robot, [], [surface], view, camera, backend)
        assert image.depth[0, 0] == depth and image.link_ids[0, 0] == 0
        np.testing.assert_array_equal(image.normals_camera[0, 0], [0, 0, -1])


def test_first_hit_planes_match_transformed_full_mesh_without_mutating_links():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("embreex")
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    joint = Joint("joint", "base", "arm", pose(translation=[0.35, 0.1, -0.4]), np.eye(3)[0])
    robot = Robot("base", [joint])
    box = trimesh.creation.box(extents=[0.7, 0.5, 0.1])
    # A degenerate face and a remote, unreferenced vertex test face offsets
    # and the distinct roles of scene scale and origin.
    mesh = trimesh.Trimesh(
        vertices=np.vstack([box.vertices, [-9, -8, 7]]),
        faces=np.vstack([[0, 0, 0], box.faces]),
        process=False,
    )
    surfaces = [Surface(link, [[0, 0, 0]], [[0, 0, 1]], mesh) for link in ("base", "arm")]
    original = mesh.vertices.copy(), mesh.faces.copy()
    camera = Pinhole(24, 20, 19, 19, 11.5, 9.5)
    view = pose(so3_exp([0.03, -0.1, 0.04]), [0.2, 0.0, -1.5])
    directions = camera.rays() @ view[:3, :3].T
    origins = np.tile(view[:3, 3], (len(directions), 1))
    for angle in (-0.2, 0.7):
        transforms = robot.fk([angle])
        world = trimesh.util.concatenate(
            [mesh.copy().apply_transform(transforms[s.link]) for s in surfaces]
        )
        hits, rays, faces = RayMeshIntersector(world).intersects_location(
            origins, directions, multiple_hits=False
        )
        image = render_depth(robot, [angle], surfaces, view, camera)
        assert image.link_names == ["base", "arm"]
        assert set(image.link_ids.flat) == {-1, 0, 1}
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(image.depth)), rays)
        np.testing.assert_array_equal(image.link_ids.ravel()[rays], faces // len(mesh.faces))
        np.testing.assert_array_equal(
            image.depth.ravel()[rays], transform_points(inverse(view), hits)[:, 2]
        )
        np.testing.assert_array_equal(
            image.normals_camera.reshape(-1, 3)[rays], world.face_normals[faces] @ view[:3, :3]
        )
    np.testing.assert_array_equal(mesh.vertices, original[0])
    np.testing.assert_array_equal(mesh.faces, original[1])


def test_axial_noise_and_quantization_are_before_unprojection():
    depth = np.array([[1.0, 1.0], [np.nan, 2.0]])
    noise = DepthNoise(sigma_m=0.0, scale_bias=0.1, quantization_m=0.01)
    changed = corrupt_depth(depth, noise, np.random.default_rng(0))
    np.testing.assert_allclose(changed, [[1.1, 1.1], [np.nan, 2.2]])
    image = DepthImage(depth, np.zeros((2, 2), int), np.zeros((2, 2, 3)), ["base"])
    camera = Pinhole(2, 2, 1, 1, 0, 0)
    points, pixels = depth_points(image, camera, noise=noise, seed=0)
    np.testing.assert_array_equal(pixels, [0, 1, 3])
    np.testing.assert_allclose(points, [[0, 0, 1.1], [1.1, 0, 1.1], [2.2, 2.2, 2.2]])


def test_render_cache_tracks_geometry_camera_and_link_boundaries():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("embreex")
    robot = Robot("base", [])
    front = trimesh.creation.box()
    rear = front.copy().apply_translation([0, 0, 1.0])
    combined = trimesh.util.concatenate([rear, front])
    camera = Pinhole(3, 3, 4, 4, 1, 1)
    cache = RenderCache(32768)

    def render(meshes, z=-1.5, lens=camera):
        surfaces = [Surface("base", [[0, 0, 0]], [[0, 0, 1]], m) for m in meshes]
        return render_depth(robot, [], surfaces, pose(translation=[0, 0, z]), lens, cache=cache)

    first = render([rear, front])
    assert first.link_ids[1, 1] == 1
    first.depth[:] = 17
    first.link_ids[:] = 23
    first.normals_camera[:] = 99
    first.link_names.clear()
    copied = render([rear.copy(), front.copy()])
    assert copied.depth[1, 1] == 1 and copied.link_ids[1, 1] == 1
    assert copied.link_names == ["base", "base"]
    np.testing.assert_array_equal(copied.normals_camera[1, 1], [0, 0, -1])
    assert render([combined]).link_ids[1, 1] == 0
    assert render([rear, front], z=-2.5).depth[1, 1] == 2
    clipped = Pinhole(3, 3, 4, 4, 1, 1, near=1.5)
    assert np.isnan(render([rear, front], lens=clipped).depth[1, 1])
    front.apply_translation([0, 0, 0.25])
    assert render([rear, front]).depth[1, 1] == 1.25
    assert (cache.hits, cache.misses) == (1, 5)


def test_render_cache_evicts_least_recently_used_poses_and_skips_oversized_frames():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("embreex")
    robot = Robot("base", [Joint("q", "base", "arm", pose(), np.eye(3)[2], "prismatic")])
    surfaces = [Surface("arm", [[0, 0, 0]], [[0, 0, 1]], trimesh.creation.box())]
    camera = Pinhole(1, 1, 1, 1, 0, 0)
    view = pose(translation=[0, 0, -1.5])
    with pytest.raises(ValueError, match="nonnegative"):
        RenderCache(-1)
    cache = RenderCache(2 * (8 + 4 + 3 * 8))
    for q in [0, 1, 0, 2]:
        assert render_depth(robot, [q], surfaces, view, camera, cache=cache).depth[0, 0] == 1 + q
    assert cache.retained_bytes == cache.max_bytes
    assert (cache.hits, cache.misses) == (1, 3)
    render_depth(robot, [2], surfaces, view, Pinhole(4, 4, 1, 1, 0, 0), cache=cache)
    for q in [0, 1]:
        render_depth(robot, [q], surfaces, view, camera, cache=cache)
    assert cache.retained_bytes == cache.max_bytes
    assert (cache.hits, cache.misses) == (2, 5)


@pytest.mark.parametrize("backend", ["embreex", "rtree"])
def test_sparse_render_cache_restores_clean_pixels_independently(backend):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip(backend)
    robot = Robot("base", [])
    surfaces = [Surface("base", [[0, 0, 0]], [[0, 0, 1]], trimesh.creation.box())]
    camera = Pinhole(23, 16, 6.1, 6.1, 7, 8)
    view = pose(translation=[0, 0, -1.5])

    def render(cache):
        image = render_depth(robot, [], surfaces, view, camera, backend, cache=cache)
        return image.depth, image.link_ids, image.normals_camera

    expected = render(None)
    count = np.count_nonzero(expected[1] >= 0)
    assert 0 < count < expected[0].size // 4
    size = count * (8 + 4 + 3 * 8 + np.dtype(np.intp).itemsize)
    cache = RenderCache(size)
    for _ in range(3):
        for actual, clean in zip(render(cache), expected, strict=True):
            assert (actual.shape, actual.dtype) == (clean.shape, clean.dtype)
            assert actual.tobytes() == clean.tobytes()
            actual.fill(17)
    assert (cache.hits, cache.misses, cache.retained_bytes) == (2, 1, size)
    for capacity in (0, size - 1):
        small = RenderCache(capacity)
        render(small)
        render(small)
        assert (small.hits, small.misses, small.retained_bytes) == (0, 2, 0)


def test_render_cache_accounts_for_mixed_dense_and_sparse_evictions():
    def draw(count):
        depth = np.full((16, 16), np.nan)
        labels = np.full(depth.shape, -1, dtype=np.int32)
        normals = np.full((*depth.shape, 3), np.nan)
        pixels = np.arange(count) * 3
        depth.flat[pixels] = 1
        labels.flat[pixels] = pixels % 2
        normals.reshape(-1, 3)[pixels] = [-0.0, 0.0, -1.0]
        return depth, labels, normals

    dense = 256 * 36
    sparse = 64 * (36 + np.dtype(np.intp).itemsize)
    cache = RenderCache(dense + sparse)
    cache._render("quarter", lambda: draw(64))
    cache._render("over", lambda: draw(65))
    assert cache.retained_bytes == dense + sparse
    restored = cache._render("quarter", lambda: pytest.fail("expected a cache hit"))
    for actual, expected in zip(restored, draw(64), strict=True):
        assert actual.tobytes() == expected.tobytes()
    cache._render("other", lambda: draw(64))
    assert cache.retained_bytes == 2 * sparse  # evicted the least recently used dense view
    cache._render("empty", lambda: draw(0))
    assert cache.retained_bytes == dense + sparse
    cache._render("other", lambda: pytest.fail("expected the newer sparse entry"))
    assert (cache.hits, cache.misses) == (2, 4)


def test_depth_noise_is_reproducible_and_does_not_mutate_input():
    depth = np.ones((30, 40))
    noise = DepthNoise(dropout=0.2, outlier_fraction=0.1)
    first = corrupt_depth(depth, noise, np.random.default_rng(42))
    second = corrupt_depth(depth, noise, np.random.default_rng(42))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(depth, np.ones_like(depth))
    assert np.isnan(first).sum() > 100


@pytest.mark.parametrize("backend", ["embreex", "rtree"])
def test_sequence_cache_skips_world_mesh_assembly_and_distinguishes_joint_origins(
    monkeypatch, backend
):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip(backend)
    from omnicalib import render

    def model(z):
        origin = pose(translation=[0, 0, z])
        return Robot("base", [Joint("q", "base", "arm", origin, np.eye(3)[2], "prismatic")])

    mesh = trimesh.creation.box()
    surfaces = [Surface("arm", [[0, 0, 0]], [[0, 0, 1]], mesh)]
    view = pose(translation=[0, 0, -1.5])
    lens = Pinhole(3, 3, 3, 3, 1, 1)
    cache = RenderCache(4096)
    calls = []
    original = render._world_geometry

    def assemble(items, transforms):
        calls.append(transforms["arm"].copy())
        return original(items, transforms)

    monkeypatch.setattr(render, "_world_geometry", assemble)
    sequence = render._depth_renderer(model(0), surfaces, view, lens, backend, cache=cache)
    for q in [0, 1, 0]:
        assert sequence([q]).depth[1, 1] == pytest.approx(1 + q)
    assert len(calls) == 2

    # The same q with a new joint origin is a different world pose. The
    # resulting pose at q=0.75 was already drawn by the first sequence.
    changed = render._depth_renderer(model(0.25), surfaces, view, lens, backend, cache=cache)
    assert changed([0]).depth[1, 1] == pytest.approx(1.25)
    assert changed([0.75]).depth[1, 1] == pytest.approx(2)
    assert (len(calls), cache.hits, cache.misses) == (3, 2, 3)


def test_render_measurement_verifies_image_bytes_and_rejects_partial_cache_hits(tmp_path, monkeypatch):
    from dataclasses import asdict
    from pathlib import Path
    from types import SimpleNamespace

    pytest.importorskip("resource")
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("embreex")
    from omnicalib import assets, dataset
    from scripts.benchmark_render import _sequence

    robot = Robot("base", [Joint("q", "base", "arm", pose(), np.eye(3)[2], "prismatic")])
    mesh = trimesh.creation.box()
    surfaces = [Surface("arm", [[0, 0, 0]], [[0, 0, 1]], mesh)]
    urdf = tmp_path / "arm.urdf"
    urdf.write_bytes(b"fixture")
    spec = {"surface_links": ["arm"]}
    observations = SimpleNamespace(
        joint_names=["q"],
        frames=[None, None],
        metadata={"intrinsics": asdict(Pinhole(128, 128, 90, 90, 63.5, 63.5))},
        truth={
            "actual_joint_positions": [[0.0], [0.25]],
            "camera_transform": pose(translation=[0, 0, -1.5]),
        },
    )
    monkeypatch.chdir(Path(assets.__file__).resolve().parents[1])
    monkeypatch.setattr(assets, "load_asset_config", lambda *_: (spec, urdf, robot))
    monkeypatch.setattr(assets, "sample_urdf_surfaces", lambda *_: (surfaces, []))
    monkeypatch.setattr(dataset, "load_dataset", lambda *_, **kw: observations)

    cold = _sequence(None, None, None)
    warm = _sequence(None, None, None, warm_cache_mib=2)
    assert warm["cache_hits"] == 2 and "cache_hits" not in cold
    assert warm["sequence"] == cold["sequence"]
    assert 1024**2 < warm["retained_pixel_bytes"] < 2 * 1024**2
    with pytest.raises(ValueError, match="warm-cache-mib"):
        _sequence(None, None, None, warm_cache_mib=1)
