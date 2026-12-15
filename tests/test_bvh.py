"""The optional hierarchy must reproduce the R-tree's inclusive search."""

import gc
import hashlib
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import omnicalib
from omnicalib import proximity
from omnicalib.proximity import CandidateCache, TriangleIndex


@pytest.fixture
def native():
    if proximity._native is None:
        pytest.skip("Optional C++ triangle accelerator is unavailable")
    return proximity._native


def test_disabled_stale_and_foreign_extensions_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("OMNICALIB_DISABLE_NATIVE", "1")
    assert proximity._load_native() is None
    monkeypatch.delenv("OMNICALIB_DISABLE_NATIVE")
    local = Path(proximity.__file__).parent / "_bvh.so"
    module = SimpleNamespace(__file__=str(local), source_sha256="outdated")
    monkeypatch.setattr(omnicalib, "_bvh", module, raising=False)
    assert proximity._load_native() is None
    module.__file__ = str(tmp_path / local.name)
    module.source_sha256 = hashlib.sha256(local.with_suffix(".cpp").read_bytes()).hexdigest()
    assert proximity._load_native() is None


def test_explicit_backend_selection(monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    mesh = trimesh.creation.box()
    with pytest.raises(ValueError, match="triangle search"):
        TriangleIndex(mesh, backend="unknown")
    monkeypatch.setattr(proximity, "_native", None)
    assert TriangleIndex(mesh).backend == "rtree"
    assert proximity.triangle_backend() == {"name": "rtree"}
    with pytest.raises(RuntimeError, match="unavailable"):
        TriangleIndex(mesh, backend="native")


@pytest.mark.parametrize("scale", [0.001, 1.0, 100.0])
def test_native_projections_agree_exactly_with_rtree(native, scale):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    rng = np.random.default_rng(2163)
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=scale)
    index = TriangleIndex(mesh)
    assert index.backend == "native"
    reference = TriangleIndex(mesh, backend="rtree")
    points = rng.normal(0, scale, (160, 6))[:, ::2]
    points[:10] = mesh.vertices[:10]
    limits = rng.uniform(0.0, scale, size=len(points))
    limits[::3], limits[::7] = 0.0, np.inf
    cache = CandidateCache(8 * 1024**2)
    for bound in (None, 0.0, 0.25 * scale, limits):
        expected = reference.query(points, bound)
        result = index.query(points, bound, cache=cache)
        for got, want in zip(result, expected, strict=True):
            np.testing.assert_array_equal(got, want)
            assert got.dtype == want.dtype
            assert got.flags.writeable
    assert not cache._entries


@pytest.mark.parametrize("backend", ["rtree", "native"])
def test_improvements_preserve_row_order_link_ties_and_inclusive_limits(backend):
    trimesh = pytest.importorskip("trimesh")
    if backend == "native" and proximity._native is None:
        pytest.skip("Optional C++ triangle accelerator is unavailable")
    if backend == "rtree":
        pytest.importorskip("rtree")
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 2, 2]],
        faces=[[0, 1, 2]],
        process=False,
    )
    index = TriangleIndex(mesh, backend=backend)
    points = np.array([[0.25, 0.25, 0.125]] * 4 + [[1, 1, 0]] * 3 + [[0, 0, 0]])
    # The last three nonzero distances are sqrt(1/2). Squaring this
    # rounded distance would spuriously make the first link lose a tie.
    edge = np.sqrt(0.5)
    best = np.array([1, 0.125, 1, 1, edge, 1, 1, 1])
    limits = np.array([0.125, 1, np.nextafter(0.125, 0), -1, 1, edge, 0.25, 0])
    rows, closest, distances, ids = index.improvements(points, best, limits)
    np.testing.assert_array_equal(rows, [0, 5, 7])
    np.testing.assert_array_equal(closest, [[0.25, 0.25, 0], [0.5, 0.5, 0], [0, 0, 0]])
    np.testing.assert_array_equal(distances, [0.125, edge, 0])
    np.testing.assert_array_equal(ids, [0, 0, 0])
    assert index.improvements(points, best * 0, limits) is None
    assert index.improvements(points[:0], best[:0], limits[:0]) is None
    with pytest.raises(ValueError, match="distance arrays"):
        index.improvements(points, best[:1], limits)
    with pytest.raises(ValueError, match="distance arrays"):
        index.improvements(points[:, :2], best, limits)


def test_native_compact_results_match_independent_dense_queries(native):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    mesh = trimesh.creation.icosphere(subdivisions=2)
    index = TriangleIndex(mesh)
    rng = np.random.default_rng(19747)
    points = rng.normal(size=(800, 6))[:, ::2]
    best, limits = rng.uniform(0, 2, size=(800, 2)).T
    best[::5] = np.inf
    limits[::9] = -1
    limits[::7] = np.inf
    for array in (points, best, limits):
        array.flags.writeable = False
    expected = TriangleIndex(mesh, backend="rtree").query(points)
    select = np.flatnonzero((expected[1] < best) & (expected[1] <= limits))
    rows, *hits = index.improvements(points, best, limits)
    np.testing.assert_array_equal(rows, select)
    for actual, full in zip(hits, expected, strict=True):
        np.testing.assert_array_equal(actual, full[select])


def test_exact_ties_across_leaves_and_empty_rows(native):
    trimesh = pytest.importorskip("trimesh")
    # Duplicate faces in opposite winding order, plus collapsed triangles.
    faces = np.tile([[0, 1, 2], [2, 1, 0], [1, 1, 1]], (101, 1))
    mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=faces, process=False)
    index = TriangleIndex(mesh, backend="native")
    points = np.array([[2, 2, 2], [0.25, 0.25, 0], [1, 0, 0], [0, 0, 1], [0, 0.5, -0.125]])
    hits, distances, ids = index.query(np.asfortranarray(points), [0, 0, 0, 0, 0.125])
    np.testing.assert_array_equal(ids, [-1, 0, 0, -1, 0])
    np.testing.assert_array_equal(distances, [np.inf, 0.0, 0.0, np.inf, 0.125])
    assert np.isnan(hits[[0, 3]]).all()
    np.testing.assert_array_equal(hits[-1], [0, 0.5, 0])


def test_all_six_box_planes_are_inclusive_at_one_ulp_resolution(native):
    # A point mesh gives every branch the same zero-volume bounds.
    tree = native.build(np.zeros((75, 3, 3)))
    limit = 0.125
    radius = limit + 1e-10
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    points = np.vstack((radius * directions, np.nextafter(radius, np.inf) * directions))
    closest, _, ids = native.project(tree, points, np.full(len(points), limit), 1e-13)
    np.testing.assert_array_equal(np.frombuffer(ids, np.int64), [0] * 6 + [-1] * 6)
    projected = np.frombuffer(closest, float).reshape(-1, 3)
    np.testing.assert_array_equal(projected[:6], 0.0)
    assert np.isnan(projected[6:]).all()


def test_native_buffers_keep_geometry_alive_and_release_it_with_tree(native):
    # A byte offset of one exercises unaligned, contiguous NumPy input.
    storage = bytearray(1 + 9 * 8)
    triangles = np.ndarray((1, 3, 3), np.float64, buffer=storage, offset=1)
    triangles[0] = np.eye(3)
    reference = weakref.ref(triangles)
    tree = native.build(triangles)
    del triangles
    gc.collect()
    assert reference() is not None
    points = np.array([[0.0, 0.0, 1.0]])
    result = native.project(tree, points, np.zeros(1), 1e-13)
    del tree
    gc.collect()
    assert reference() is None
    np.testing.assert_array_equal(np.frombuffer(result[0]), points[0])
    np.testing.assert_array_equal(np.frombuffer(result[2], dtype=np.int64), [0])


def test_native_rejects_malformed_buffers_before_traversal(native):
    for triangles in (
        np.empty((0, 3, 3)),
        np.zeros((3, 3)),
        np.zeros((1, 3, 3), dtype=np.float32),
        np.full((1, 3, 3), np.nan),
        np.zeros((2, 3, 6))[:, :, ::2],
    ):
        with pytest.raises((ValueError, BufferError)):
            native.build(triangles)
    tree = native.build(np.eye(3)[None])
    points, limits = np.zeros((2, 3)), np.zeros(2)
    with pytest.raises(ValueError):
        native.project(None, points, limits, 1e-13)
    for p, b in [(points[:1], limits), (points, points), (points.astype(np.int64), limits)]:
        with pytest.raises(ValueError):
            native.project(tree, p, b, 1e-13)
    for best in (limits[:1], points, limits.astype(np.float32)):
        with pytest.raises(ValueError):
            native.project(tree, points, limits, 1e-13, best)


@pytest.mark.parametrize("backend", ["rtree", "native"])
@pytest.mark.parametrize("face", [[0, 0, 1], [0, 1, 0], [0, 1, 1]])
def test_collapsed_edge_projects_to_the_remaining_segment_without_mutation(backend, face):
    trimesh = pytest.importorskip("trimesh")
    if backend == "native" and proximity._native is None:
        pytest.skip("Optional C++ triangle accelerator is unavailable")
    if backend == "rtree":
        pytest.importorskip("rtree")
    mesh = trimesh.Trimesh(vertices=[[0.0, 0, 0], [1.0, 0, 0]], faces=[face], process=False)
    original = mesh.triangles.copy()
    points = np.array([[-0.5, 0, 0], [0.25, 0.125, 0], [0.5, 0, 0], [2, 0, 0]])
    with np.errstate(divide="raise", invalid="raise"):
        result, distances, ids = TriangleIndex(mesh, backend=backend).query(points)
    np.testing.assert_array_equal(result, [[0, 0, 0], [0.25, 0, 0], [0.5, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(distances, [0.5, 0.125, 0.0, 1.0])
    np.testing.assert_array_equal(ids, [0, 0, 0, 0])
    np.testing.assert_array_equal(mesh.triangles, original)


def test_native_revisits_a_winner_outside_the_final_vertex_box(native):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    # At this scale the projection tolerance picks vertex A on both
    # triangles. The second triangle has the nearest vertex B. Its distance
    # excludes the initially winning first triangle from the final box.
    vertices = (
        np.array(
            [
                [0, 0, 2],
                [1, 0, 2],
                [0, 1, 2],
                [0, 0, 3],
                [0, 0, 1],
                [0, 1, 1],
                [0, 0, 0],  # This unreferenced vertex must never tighten the search.
            ]
        )
        * 1e-8
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2], [3, 4, 5]], process=False)
    p = np.zeros((1, 3))
    expected = TriangleIndex(mesh, backend="rtree").query(p)
    assert expected[2][0] == 1
    got = TriangleIndex(mesh, backend="native").query(p)
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_array_equal(a, b)
