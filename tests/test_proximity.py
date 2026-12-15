import gc
import weakref

import numpy as np
import pytest

from omnicalib.proximity import CandidateCache, TriangleIndex


def test_query_index_owns_triangle_tree_independently_of_mesh_lifetime():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    mesh = trimesh.creation.box()
    index = TriangleIndex(mesh, backend="rtree")
    reference = weakref.ref(index.triangle_tree)
    del index
    gc.collect()
    # Keep the caller's mesh alive: its cached query helpers may reference it.
    assert len(mesh.faces) == 12
    assert reference() is None


def test_cached_proximity_matches_independent_trimesh_reference():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.3)
    points = np.random.default_rng(19).normal(0, 0.3, (100, 3))
    index = TriangleIndex(mesh)
    expected, distance, _ = trimesh.proximity.closest_point(mesh, points)
    actual, got_distance, ids = index.query(points)
    np.testing.assert_allclose(got_distance, distance, atol=1e-12)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    assert (ids >= 0).all()
    limited, limits, limited_ids = index.query(points, 0.01)
    # Candidates may include farther faces; points truly within the bound must
    # still be found exactly, which is the contract used by ICP.
    near = distance < 0.01
    np.testing.assert_allclose(limits[near], distance[near], atol=1e-12)
    assert (limited_ids[near] >= 0).all()


def test_empty_triangle_query():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    index = TriangleIndex(trimesh.creation.box())
    projected, distance, ids = index.query(np.empty((0, 3)))
    assert projected.shape == (0, 3) and distance.size == ids.size == 0


@pytest.mark.parametrize("limit", [0.0, 0.125, [0.0, 0.01, 0.125, 0.125], [0, 0.1, np.inf, 0.5]])
def test_vertex_cutoff_preserves_the_original_query_boxes(monkeypatch, limit):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from omnicalib import proximity

    index = TriangleIndex(trimesh.creation.box(), backend="rtree")
    points = np.array([[0.5, 0.5, 0.5], [0.1, 0.2, 0.5], [0.5, 0.5, 0.625], [4, 4, 4]])
    original = proximity.intersection_batches
    captured = []

    def record(tree, boxes, budget):
        captured.append(boxes)
        yield from original(tree, boxes, budget)

    monkeypatch.setattr(proximity, "intersection_batches", record)
    index.query(points, limit)
    radii = np.minimum(index.vertex_tree.query(points)[0], limit)[:, None] + 1e-10
    np.testing.assert_array_equal(captured[0], np.column_stack((points - radii, points + radii)))


def test_cached_intersections_recheck_hits_misses_and_face_ties(monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from omnicalib import proximity

    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2], [2, 1, 0]],
        process=False,
    )
    index = TriangleIndex(mesh, backend="rtree")
    cache = CandidateCache(32 * 1024)
    points = np.tile([[0.2, 0.2, 0], [0.2, 0.2, 0.0002], [5, 5, 5]], (32, 1))
    moved = points.copy()
    moved[::3, 2], moved[1::3, 2] = 0.0002, 0
    outside = moved + [0, 0, 0.01]
    inputs = [points, moved, outside, outside[:-1]]
    expected = [index.query(p, 0.0) for p in inputs]
    np.testing.assert_array_equal(expected[0][2][:3], [0, -1, -1])
    np.testing.assert_array_equal(expected[1][2][:3], [-1, 0, -1])
    calls = []
    original = proximity.intersection_batches

    def record(tree, boxes, budget, **kwargs):
        calls.append(len(boxes))
        yield from original(tree, boxes, budget, **kwargs)

    monkeypatch.setattr(proximity, "intersection_batches", record)
    actual = [index.query(p, 0.0, cache=cache) for p in inputs]
    # Motion within the padded boxes skips the tree. Moving outside or
    # changing row count rebuilds the neighborhood, even for all misses.
    assert calls == [96, 96, 95]
    for before, after in zip(expected, actual, strict=True):
        for want, got in zip(before, after, strict=True):
            np.testing.assert_array_equal(got, want)


def test_partial_cache_rechecks_only_uncovered_observations(monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from omnicalib import proximity

    index = TriangleIndex(trimesh.creation.box(), backend="rtree")
    cache = CandidateCache(32 * 1024)
    points = np.random.default_rng(411).uniform(-0.2, 0.2, (100, 3))
    points[:, 2] = 0.5
    points[::5, 2] = 0.0  # interleave rows with no face intersections
    best = np.ones(len(points))
    limits = np.full(len(points), 0.0002)
    old = limits.copy()
    old[[7, 21]] = -1
    moved = points.copy()
    moved[11, 0] += 0.01  # still on the box but beyond the cached padding
    moved[12, 2] -= 0.00035  # inside the padding but outside the current radius
    limits[[2, 6, 16, 35, 63, 90]] = -1
    subset = limits.copy()
    subset[30:45] = -1
    inputs = [(points, old), (moved, limits), (moved, subset)]
    expected = [index.improvements(p, best, r) for p, r in inputs]
    calls = []
    original = proximity.intersection_batches

    def record(tree, boxes, budget, **kwargs):
        calls.append(len(boxes))
        yield from original(tree, boxes, budget, **kwargs)

    monkeypatch.setattr(proximity, "intersection_batches", record)
    for (p, r), reference in zip(inputs, expected, strict=True):
        actual = index.improvements(p, best, r, cache=cache)
        for got, want in zip(actual, reference, strict=True):
            np.testing.assert_array_equal(got, want)
        entry = cache._entries[index]
        arrays = (entry.rows, entry.boxes, entry.counts, entry.faces)
        assert sum(a.nbytes for a in arrays) + cache._remaining == 32 * 1024
    assert calls == [98, 3]  # rows 7, 11, 21 change, then only rows disappear


def test_partial_cache_overflow_streams_complete_groups_and_releases_entry(monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from omnicalib import proximity

    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2], [2, 1, 0]],
        process=False,
    )
    index = TriangleIndex(mesh, backend="rtree")
    points = np.tile([[0.25, 0.25, 0]], (51, 1))
    best = np.ones(len(points))
    limits = np.zeros(len(points))
    cache = CandidateCache(8192)
    monkeypatch.setattr(proximity, "_PROJECTION_BATCH_PAIRS", 101)
    best[17] = 0
    index.improvements(points, best, limits, cache=cache)
    assert len(cache._entries[index].faces) == 100
    best[17] = 1  # the two extra faces cannot fit alongside the retained 100
    expected = index.improvements(points, best, limits)
    actual = index.improvements(points, best, limits, cache=cache)
    np.testing.assert_array_equal(actual[0], np.arange(51))
    np.testing.assert_array_equal(actual[3], np.zeros(51, dtype=int))
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want)
    assert not cache._entries and cache._remaining == 8192


@pytest.mark.parametrize("pair_budget", [1, 11, 65536])
def test_cached_query_matches_streaming_under_pair_and_memory_limits(monkeypatch, pair_budget):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from omnicalib import proximity

    index = TriangleIndex(trimesh.creation.icosphere(subdivisions=1, radius=0.3), backend="rtree")
    rng = np.random.default_rng(452)
    points = rng.normal(0, 0.2, (80, 3))
    limits = np.linspace(0.0, 0.4, len(points))
    queries = [(points, limits), (points + 1e-5, limits * 0.8), (points[::-1], None)]
    expected = [index.query(p, r) for p, r in queries]
    monkeypatch.setattr(proximity, "_PROJECTION_BATCH_PAIRS", pair_budget)
    for byte_budget in (0, 1 << 20):
        cache = CandidateCache(byte_budget)
        for (p, r), before in zip(queries, expected, strict=True):
            for want, got in zip(before, index.query(p, r, cache=cache), strict=True):
                np.testing.assert_array_equal(got, want)
        if pair_budget < len(points) or not byte_budget:
            assert not cache._entries


def test_candidate_cache_charges_all_meshes_and_releases_replaced_batches():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    indices = [TriangleIndex(trimesh.creation.box(), backend="rtree") for _ in range(2)]
    points = np.tile([[0.5, 0.5, 0.5]], (64, 1))
    # Size the cache from an actual batch so this works on both integer widths.
    cache = CandidateCache(1 << 20)
    indices[0].query(points, 0, cache=cache)
    size = cache._entries[indices[0]].nbytes
    too_small = CandidateCache(size - 1)
    indices[0].query(points, 0, cache=too_small)
    assert not too_small._entries and too_small._remaining == size - 1
    cache = CandidateCache(size)
    for index in indices:
        index.query(points, 0, cache=cache)
    assert set(cache._entries) == {indices[0]}
    assert cache._remaining == 0
    for location in [-points, points]:
        indices[0].query(location, 0, cache=cache)
        assert cache._entries[indices[0]].nbytes + cache._remaining == size


def test_distance_ties_choose_lowest_face_with_empty_groups():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    # Duplicate triangles force exact ties; reversed index order must not affect
    # selection. Misses before, between and after hits exercise empty groups.
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2], [0, 1, 2]],
        process=False,
    )
    index = TriangleIndex(mesh, backend="rtree")
    tree = index.triangle_tree

    class ReversedTree:
        def intersection(self, box):
            return reversed(list(tree.intersection(box)))

    index.triangle_tree = ReversedTree()
    points = np.array([[5, 5, 5], [0.2, 0.2, 0.01], [6, 6, 6], [0.3, 0.3, 0], [7, 7, 7]])
    projected, distances, ids = index.query(points, 0.02)
    np.testing.assert_array_equal(ids, [-1, 0, -1, 0, -1])
    np.testing.assert_allclose(projected[[1, 3]], [[0.2, 0.2, 0], [0.3, 0.3, 0]])
    np.testing.assert_allclose(distances[[1, 3]], [0.01, 0])
    assert np.isnan(projected[[0, 2, 4]]).all()
    assert np.isinf(distances[[0, 2, 4]]).all()


@pytest.mark.parametrize("max_distance", [None, 0.0, 0.01, 0.2])
def test_triangle_queries_match_exhaustive_reference(max_distance):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.3)
    points = np.random.default_rng(53).normal(0, 0.25, (80, 3))
    projected, distances, ids = TriangleIndex(mesh).query(points, max_distance)
    expected, expected_distances, _ = trimesh.proximity.closest_point_naive(mesh, points)
    # Limited searches may return a farther candidate or no candidate. Every
    # returned hit within the limit must equal the exhaustive global nearest.
    near = np.ones(len(points), dtype=bool) if max_distance is None else distances <= max_distance
    if max_distance is not None:
        assert (ids[expected_distances <= max_distance] >= 0).all()
    np.testing.assert_allclose(distances[near], expected_distances[near], atol=1e-12)
    np.testing.assert_allclose(projected[near], expected[near], atol=1e-12)


@pytest.mark.parametrize("pair_budget", [1, 7, 64, 513])
@pytest.mark.parametrize("limited", [False, True])
def test_projection_batches_preserve_entire_query_groups(monkeypatch, pair_budget, limited):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from omnicalib import proximity

    mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.3)
    index = TriangleIndex(mesh, backend="rtree")
    points = np.random.default_rng(91).normal(0, 0.25, (60, 3))
    limits = np.linspace(0.0, 0.4, len(points)) if limited else None
    monkeypatch.setattr(proximity, "_PROJECTION_BATCH_PAIRS", len(points) * len(mesh.faces))
    expected = index.query(points, limits)
    calls = []
    original = trimesh.triangles.closest_point

    def project(triangles, observed):
        calls.append((len(triangles), len(np.unique(observed, axis=0))))
        return original(triangles, observed)

    monkeypatch.setattr(trimesh.triangles, "closest_point", project)
    monkeypatch.setattr(proximity, "_PROJECTION_BATCH_PAIRS", pair_budget)
    actual = index.query(points, limits)
    for before, after in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(after, before)
    if sum(pairs for pairs, _ in calls) > pair_budget:
        assert len(calls) > 1
    # A single query can have more candidates than the target; splitting that
    # group would change the reduction's ownership and tie-breaking semantics.
    assert all(pairs <= pair_budget or unique_points == 1 for pairs, unique_points in calls)
