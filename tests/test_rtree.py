import numpy as np
import pytest

from omnicalib._rtree import intersection_batches, triangle_tree


@pytest.mark.parametrize("backend", ["installed", "missing", "unbound"])
def test_triangle_tree_matches_inclusive_bounds_and_original_face_ids(monkeypatch, backend):
    pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from rtree import core

    if backend != "installed":
        symbol = None if backend == "missing" else lambda *args: None
        monkeypatch.setattr(core.rt, "Index_CreateWithArray", symbol, raising=False)

    rng = np.random.default_rng(240)
    triangles = rng.normal(size=(150, 3, 6))[:, :, ::2]
    triangles[0] = 0.0
    triangles[-1] = triangles[1]
    tree = triangle_tree(triangles)
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    for point in [np.zeros(3), lower[1], upper[1], np.full(3, 10.0), *rng.normal(size=(8, 3))]:
        expected = np.flatnonzero(((lower <= point) & (upper >= point)).all(axis=1))
        np.testing.assert_array_equal(sorted(tree.intersection(np.tile(point, 2))), expected)


@pytest.mark.parametrize("shape", [(0, 3, 3), (3, 3), (1, 3, 2)])
def test_triangle_tree_rejects_empty_or_non_3d_input(shape):
    pytest.importorskip("rtree")
    with pytest.raises(ValueError, match="shape"):
        triangle_tree(np.zeros(shape))


@pytest.mark.parametrize("scalar", [False, True])
def test_packed_flat_faces_keep_xyz_order_for_strided_and_scalar_queries(monkeypatch, scalar):
    pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from rtree import core

    if scalar:
        monkeypatch.setattr(core.rt, "Index_Intersects_id_v", None, raising=False)
    # X is flat, Z has many narrow bands and each face spans all of Y.
    triangles = np.array([[[9, -7, z], [9, 6, z], [9, 1, z + 1]] for z in range(40)])
    tree = triangle_tree(triangles)
    assert sorted(tree.intersection([9, -2, 13])) == [12, 13]
    boxes = np.array([
        [9, -2, 13, 9, -2, 13],
        [10, -7, 0, 11, 6, 4],
        [8, 6, 30, 9, 7, 36],
        [9, -9, 0, 9, -8, 40],
    ])
    expected = [[12, 13], [], list(range(29, 37)), []]
    for box, hits in zip(boxes, expected, strict=True):
        assert sorted(tree.intersection(box)) == hits
    faces, counts, _ = collect_batches(tree, np.asfortranarray(boxes), budget=4)
    offsets = np.r_[0, np.cumsum(counts)]
    for i, hits in enumerate(expected):
        assert sorted(faces[offsets[i] : offsets[i + 1]]) == hits


def collect_batches(tree, boxes, budget=64):
    batches = list(intersection_batches(tree, boxes, budget))
    next_row = 0
    for first, faces, counts in batches:
        assert first == next_row
        next_row += len(counts)
        assert len(faces) == counts.sum()
        assert len(faces) <= budget or np.count_nonzero(counts) == 1
    assert next_row == len(boxes)
    faces = np.concatenate([batch[1] for batch in batches]) if batches else np.empty(0, int)
    counts = np.concatenate([batch[2] for batch in batches]) if batches else np.empty(0, int)
    return faces, counts, batches


@pytest.mark.parametrize("backend", ["native", "scalar", "missing", "unbound"])
def test_dense_bulk_intersections_and_scalar_fallbacks(monkeypatch, backend):
    rtree = pytest.importorskip("rtree")
    from rtree import core

    # A leading empty group completes before a dense group cannot fit. The
    # next call must reset the native completed-row count before growing.
    # Further misses exercise global row offsets across streamed batches.
    properties = rtree.index.Property(dimension=3)
    tree = rtree.index.Index(
        ((i, (-1, -1, -1, 1, 1, 1), None) for i in range(513)), properties=properties
    )
    storage = np.array([
        [4, 4, 4, 5, 5, 5],
        [-0.1, -0.1, -0.1, 0.1, 0.1, 0.1],
        [2, 2, 2, 3, 3, 3],
        [0, 0, 0, 0, 0, 0],
        [6, 6, 6, 7, 7, 7],
    ])
    # Strided coordinates must be copied before giving pointers to the C API.
    boxes = np.repeat(storage, 2, axis=1)[:, ::2]
    expected = [sorted(tree.intersection(box)) for box in boxes]
    if backend == "scalar":
        class ScalarAdapter:
            def intersection(self, box):
                return reversed(list(tree.intersection(box)))

        actual_tree = ScalarAdapter()
    else:
        actual_tree = tree
        if backend == "missing":
            monkeypatch.setattr(core.rt, "Index_Intersects_id_v", None, raising=False)
        elif backend == "unbound":
            # A library symbol without Rtree's ctypes signature is unsafe.
            monkeypatch.setattr(core.rt, "Index_Intersects_id_v", lambda *args: None, raising=False)
    faces, counts, batches = collect_batches(actual_tree, boxes)
    assert len(batches) > 1
    assert counts.dtype.kind == "i"
    np.testing.assert_array_equal(counts, [0, 513, 0, 513, 0])
    starts = np.r_[0, np.cumsum(counts)]
    for i, row in enumerate(expected):
        assert sorted(faces[starts[i] : starts[i + 1]]) == row


def test_empty_bulk_intersections_and_invalid_shape():
    rtree = pytest.importorskip("rtree")
    tree = rtree.index.Index(properties=rtree.index.Property(dimension=3))
    faces, counts, _ = collect_batches(tree, np.empty((0, 6)))
    assert faces.size == counts.size == 0
    with pytest.raises(ValueError, match="shape"):
        list(intersection_batches(tree, np.zeros((2, 4))))
    with pytest.raises(ValueError, match="positive"):
        list(intersection_batches(tree, np.zeros((1, 6)), max_pairs=0))


@pytest.mark.parametrize("scalar", [False, True])
def test_complete_only_rejects_overflow_without_returning_partial_groups(scalar):
    rtree = pytest.importorskip("rtree")
    tree = rtree.index.Index(
        ((i, (-1, -1, -1, 1, 1, 1), None) for i in range(17)),
        properties=rtree.index.Property(dimension=3),
    )

    class ScalarAdapter:
        def intersection(self, box):
            return tree.intersection(box)

    index = ScalarAdapter() if scalar else tree
    hit, miss = np.zeros(6), np.full(6, 2.0)
    for boxes, budget in [([hit], 16), ([miss, hit], 16), ([hit, miss, hit], 33)]:
        assert not list(intersection_batches(index, boxes, budget, complete_only=True))
    # An exact fit includes empty rows, even the trailing one.
    batches = intersection_batches(index, [hit, miss, hit, miss], 34, complete_only=True)
    (first, faces, counts), = batches
    assert first == 0
    np.testing.assert_array_equal(counts, [17, 0, 17, 0])
    np.testing.assert_array_equal(np.sort(faces.reshape(2, 17)), [np.arange(17)] * 2)


@pytest.mark.parametrize("scalar", [False, True])
def test_streamed_batches_own_arrays_and_keep_distinct_query_results(scalar):
    rtree = pytest.importorskip("rtree")
    tree = rtree.index.Index(properties=rtree.index.Property(dimension=3))
    for i in range(40):
        tree.insert(i, (-1, -1, -1, 1, 1, 1))
        tree.insert(i + 1000, (9, 9, 9, 11, 11, 11))
    boxes = np.array([
        [0, 0, 0, 0, 0, 0], [3, 3, 3, 4, 4, 4],
        [10, 10, 10, 10, 10, 10], [0, 0, 0, 0, 0, 0],
        [3, 3, 3, 4, 4, 4], [10, 10, 10, 10, 10, 10],
    ])
    expected = [sorted(tree.intersection(box)) for box in boxes]

    class ScalarAdapter:
        def intersection(self, box):
            return reversed(list(tree.intersection(box)))

    faces, counts, batches = collect_batches(ScalarAdapter() if scalar else tree, boxes)
    assert len(batches) == 4
    offsets = np.r_[0, np.cumsum(counts)]
    for row, ids in enumerate(expected):
        assert sorted(faces[offsets[row] : offsets[row + 1]]) == ids
    for index, (_, batch_faces, batch_counts) in enumerate(batches):
        for _, other_faces, other_counts in batches[index + 1 :]:
            assert not np.shares_memory(batch_faces, other_faces)
            assert not np.shares_memory(batch_counts, other_counts)


def test_dense_triangle_ties_match_scalar_candidate_order():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from omnicalib.proximity import TriangleIndex

    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=np.tile([[0, 1, 2]], (513, 1)),
        process=False,
    )
    index = TriangleIndex(mesh, backend="rtree")
    points = np.array([[5, 5, 5], [0.2, 0.2, 0.01], [6, 6, 6], [0.3, 0.3, 0]])
    bulk = index.query(points, [0.02, 0.02, 0.02, 0.0])
    np.testing.assert_array_equal(bulk[2], [-1, 0, -1, 0])
    tree = index.triangle_tree

    class ScalarAdapter:
        def intersection(self, box):
            return reversed(list(tree.intersection(box)))

    index.triangle_tree = ScalarAdapter()
    scalar = index.query(points, [0.02, 0.02, 0.02, 0.0])
    for expected, actual in zip(scalar, bulk, strict=True):
        np.testing.assert_array_equal(actual, expected)
