"""Bulk R-tree intersections, including NumPy 1.x buffer-growth compatibility.

The native buffer loop is adapted from Rtree 1.4.1's Index.intersection_v:
https://github.com/Toblerity/rtree/blob/1.4.1/rtree/index.py

The MIT License (MIT)

Copyright (c) 2018: Sean C. Gillies, Howard Butler and contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import ctypes
import operator
from itertools import islice

import numpy as np


def triangle_tree(triangles):
    """Build a private 3D index, with triangle positions as the face IDs."""
    from rtree import core, index

    triangles = np.asarray(triangles, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
        raise ValueError("Expected nonempty 3D triangles with shape (N,3,3)")

    # Rtree 1.3 and older libspatialindex builds lack array bulk loading.
    # Only use the array constructor when Rtree has bound the native API.
    native = getattr(core.rt, "Index_CreateWithArray", None)
    if not getattr(native, "argtypes", None):
        from trimesh.triangles import bounds_tree

        return bounds_tree(triangles)

    # ICP makes many small, local queries. Smaller nodes reduce the number
    # of unrelated bounds examined, especially on high-resolution meshes.
    properties = index.Property(dimension=3, index_capacity=32, leaf_capacity=32)
    ids = np.arange(len(triangles), dtype=np.int64)
    bounds = (ids, triangles.min(axis=1), triangles.max(axis=1))
    return index.Index(bounds, properties=properties)


def _pack_candidates(candidates):
    counts = np.fromiter(map(len, candidates), dtype=int, count=len(candidates))
    faces = np.concatenate([ids for ids in candidates if ids]) if counts.any() else []
    return np.asarray(faces, dtype=int), counts


def _scalar_batches(tree, boxes, max_pairs, complete_only):
    first, pairs, candidates = 0, 0, []
    for row, box in enumerate(boxes):
        ids = tree.intersection(box)
        if complete_only:
            ids = islice(ids, max_pairs - pairs + 1)
        ids = list(ids)
        if pairs + len(ids) > max_pairs:
            if complete_only:
                return
            if candidates:
                yield first, *_pack_candidates(candidates)
                first, pairs, candidates = row, 0, []
        candidates.append(ids)
        pairs += len(ids)
    if candidates:
        yield first, *_pack_candidates(candidates)


def intersection_batches(tree, boxes, max_pairs=65536, *, complete_only=False):
    """Yield (first row, face IDs, counts) for complete 3D query groups.

    Older libspatialindex builds and scalar-only adapters use the same scalar
    intersection API as before. Each batch owns its arrays. The pair target
    bounds candidate storage unless a single query has more intersections.
    Python integer sizes avoid NumPy 1.x unsigned-count promotion on growth.

    For an optional cache fill, complete_only yields nothing unless the
    entire request fits in one batch. This also avoids growing the native
    buffer for a single dense row in an expanded search box.
    """
    from rtree import core
    from rtree.index import Index

    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 6:
        raise ValueError("Expected interleaved 3D query boxes with shape (N,6)")
    max_pairs = operator.index(max_pairs)
    if max_pairs < 1:
        raise ValueError("Candidate pair target must be positive")
    count = len(boxes)
    if count == 0:
        return
    native = getattr(core.rt, "Index_Intersects_id_v", None)
    if not getattr(native, "argtypes", None) or not isinstance(tree, Index):
        yield from _scalar_batches(tree, boxes, max_pairs, complete_only)
        return

    lower = np.ascontiguousarray(boxes[:, :3], dtype=np.float64)
    upper = np.ascontiguousarray(boxes[:, 3:], dtype=np.float64)
    faces = np.empty(max_pairs, dtype=np.int64)
    counts = np.empty(count, dtype=np.uint64)
    completed = ctypes.c_int64(0)
    first = 0
    while first < count:
        # libspatialindex does not write nr if the first query cannot fit.
        completed.value = 0
        native(
            tree.handle,
            count - first,
            3,
            len(faces),
            3,
            1,
            lower[first:].ctypes.data,
            upper[first:].ctypes.data,
            faces.ctypes.data,
            counts[first:].ctypes.data,
            ctypes.byref(completed),
        )
        if complete_only and completed.value != count:
            return
        if completed.value:
            batch_counts = counts[first : first + completed.value].astype(int)
            yield first, faces[: int(batch_counts.sum())].copy(), batch_counts
            first += completed.value
            if len(faces) > max_pairs:
                faces = np.empty(max_pairs, dtype=np.int64)
        else:
            required = int(counts[first])
            if required <= len(faces):
                raise RuntimeError("Native bulk intersection made no progress")
            faces.resize(required, refcheck=False)
