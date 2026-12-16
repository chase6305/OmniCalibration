"""Cached, exact unsigned point-to-triangle queries for static link meshes.

Bound candidate triangles by the nearest mesh vertex distance.
Any nearer point must lie in that box, so the candidate reduction is exact.
Both the optional native hierarchy and the R-tree use inclusive boxes.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ._rtree import intersection_batches, triangle_tree

_PROJECTION_BATCH_PAIRS = 16384
_MIN_CACHE_ROWS = 24
_CACHE_PADDING_M = 0.0005


def _load_native():
    if os.environ.get("OMNICALIB_DISABLE_NATIVE") == "1":
        return None
    try:
        from . import _bvh

        if Path(_bvh.__file__).resolve().parent != Path(__file__).resolve().parent:
            return None
        # An editable checkout can change while an older extension is still
        # installed. Only use the binary built from this copy of the source.
        source = Path(__file__).with_name("_bvh.cpp").read_bytes()
    except (ImportError, OSError):
        return None
    if getattr(_bvh, "source_sha256", None) == hashlib.sha256(source).hexdigest():
        return _bvh
    return None


_native = _load_native()


def triangle_backend():
    """Identify the default implementation for benchmark manifests."""
    if _native is None:
        return {"name": "rtree"}
    return {
        "name": "native",
        "binary_sha256": hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
    }


def box_distances(bounds, points):
    """Euclidean lower bounds on distances to a link's surface."""
    delta = np.maximum(np.maximum(bounds[0] - points, points - bounds[1]), 0.0)
    squared = delta * delta
    return np.sqrt(squared[:, 0] + squared[:, 1] + squared[:, 2])


def _native_arrays(closest, squared, ids):
    distances = np.frombuffer(squared, dtype=np.float64)
    np.sqrt(distances, out=distances)
    return (
        np.frombuffer(closest, dtype=np.float64).reshape(-1, 3),
        distances,
        np.frombuffer(ids, dtype=np.int64).astype(int, copy=False),
    )


def _projection_triangles(mesh):
    triangles = np.ascontiguousarray(mesh.triangles, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
        raise ValueError("Expected nonempty 3D triangles with shape (N,3,3)")
    # A repeated first vertex can give a 0/0 projection onto AB. Present
    # [A,A,C] as [A,C,A] so the same segment has a usable first edge.
    # Leave the caller's vertices, face numbering and normals intact.
    repeated = (triangles[:, 0] == triangles[:, 1]).all(axis=1)
    if repeated.any():
        triangles = triangles.copy()
        triangles[repeated, 1:] = triangles[repeated, 2:0:-1]
    return triangles


@dataclass
class _Neighborhood:
    boxes: np.ndarray
    faces: np.ndarray
    counts: np.ndarray
    rows: np.ndarray | None = None

    @property
    def nbytes(self):
        ids = 0 if self.rows is None else self.rows.nbytes
        return self.boxes.nbytes + self.faces.nbytes + self.counts.nbytes + ids

    def covers(self, boxes):
        return (
            self.boxes.shape == boxes.shape
            and (self.boxes[:, :3] <= boxes[:, :3]).all()
            and (self.boxes[:, 3:] >= boxes[:, 3:]).all()
        )

    def reusable(self, boxes, rows):
        # ICP can add or drop observations between calls. Their sorted row
        # numbers identify potential matches. The entire current query box
        # must also fit the previous one.
        prior = np.searchsorted(self.rows, rows)
        np.minimum(prior, len(self.rows) - 1, out=prior)
        saved = self.boxes[prior]
        keep = (self.rows[prior] == rows) & np.all(
            (saved[:, :3] <= boxes[:, :3]) & (saved[:, 3:] >= boxes[:, 3:]), axis=1
        )
        return keep, prior[keep]

    def merge(self, keep, prior, padded, faces, counts):
        """Interleave complete face groups in the new observation order."""
        padded[keep] = self.boxes[prior]
        combined = np.empty(len(keep), dtype=int)
        combined[keep], combined[~keep] = self.counts[prior], counts
        groups = np.repeat(keep, combined)
        selected = np.zeros(len(self.counts), dtype=bool)
        selected[prior] = True
        result = np.empty(len(groups), dtype=self.faces.dtype)
        result[groups] = self.faces[np.repeat(selected, self.counts)]
        result[~groups] = faces
        return result, combined

    def clip(self, triangles, boxes):
        """Recover the exact inclusive intersections inside the cached boxes."""
        rows = np.repeat(np.arange(len(self.counts)), self.counts)
        # Compare one axis at a time to avoid allocating XYZ bounds for
        # every point-face pair, or gathering the same query boxes twice.
        vertices = triangles.take(self.faces, axis=0).transpose(2, 1, 0)
        bounds = boxes.take(rows, axis=0).reshape(-1, 2, 3).transpose(2, 1, 0)
        keep = np.ones(len(rows), dtype=bool)
        for (a, b, c), (lo, hi) in zip(vertices, bounds, strict=True):
            keep &= np.minimum(a, np.minimum(b, c)) <= hi
            keep &= np.maximum(a, np.maximum(b, c)) >= lo
        return self.faces[keep], np.bincount(rows[keep], minlength=len(boxes))


class CandidateCache:
    """Bounded, per-frame reuse of R-tree candidates across ICP iterations.

    Each static mesh can retain one complete batch. With ICP row IDs, a
    partial hit only needs new intersections for uncovered observations.
    Both fresh and reused batches are clipped to the current query boxes
    before projection, including groups with no intersections.
    """

    def __init__(self, max_bytes):
        self._remaining = max_bytes
        self._entries = {}

    def lookup(self, index, boxes, max_pairs, rows=None):
        if len(boxes) < _MIN_CACHE_ROWS:
            return None
        previous = self._entries.get(index)
        if previous is not None:
            if len(previous.faces) <= max_pairs and previous.covers(boxes):
                return previous
            self._remaining += previous.nbytes
            del self._entries[index]

        # Only attempt to retain a complete batch. If the padded search
        # overflows, stream the original, smaller boxes as usual.
        available = self._remaining - boxes.nbytes - len(boxes) * np.dtype(int).itemsize
        if rows is not None:
            available -= rows.nbytes
        capacity = min(max_pairs, available // np.dtype(np.int64).itemsize)
        if capacity < 1:
            return None
        padded = boxes.copy()
        padded[:, :3] -= _CACHE_PADDING_M
        padded[:, 3:] += _CACHE_PADDING_M
        requests = padded
        reuse = None
        if previous is not None and previous.rows is not None and rows is not None:
            keep, prior = previous.reusable(boxes, rows)
            # Avoid a merge for just a handful of reusable observations.
            if len(prior) >= _MIN_CACHE_ROWS // 2:
                retained = int(previous.counts[prior].sum())
                if retained < capacity:
                    capacity -= retained
                    reuse = keep, prior
                    requests = padded[~keep]
        if len(requests):
            batches = intersection_batches(
                index.triangle_tree, requests, capacity, complete_only=True
            )
            batch = next(batches, None)
            if batch is None:
                return None
            _, faces, counts = batch
        else:
            faces = counts = np.empty(0, dtype=np.int64)
        if reuse is not None:
            faces, counts = previous.merge(*reuse, padded, faces, counts)
        entry = _Neighborhood(padded, faces, counts, rows)
        self._entries[index] = entry
        self._remaining -= entry.nbytes
        return entry


class TriangleIndex:
    """Index one static mesh, using the native hierarchy when available."""

    def __init__(self, mesh, *, backend="auto"):
        if backend == "auto":
            backend = "native" if _native is not None else "rtree"
        if backend not in ("native", "rtree"):
            raise ValueError("Choose auto, native or rtree triangle search")
        self.backend = backend
        self.triangles = _projection_triangles(mesh)
        self.normals = np.asarray(mesh.face_normals)
        self.bounds = np.asarray(mesh.bounds)
        if backend == "native":
            if _native is None:
                raise RuntimeError("Native triangle search is unavailable")
            self.triangle_tree = _native.build(self.triangles)
        else:
            self.vertex_tree = cKDTree(
                np.asarray(mesh.vertices)[mesh.referenced_vertices],
                leafsize=32,
                balanced_tree=False,
                compact_nodes=False,
            )
            self.triangle_tree = triangle_tree(self.triangles)

    def improvements(self, points, best, limits, *, cache=None):
        """Find rows strictly improving on earlier links within inclusive search limits.

        ICP supplies link-local coordinates and one distance of each kind per
        observation. A negative search limit excludes that row.
        """
        points = np.ascontiguousarray(points, dtype=float)
        best = np.ascontiguousarray(best, dtype=float)
        limits = np.ascontiguousarray(limits, dtype=float)
        n = len(points)
        if points.shape != (n, 3) or best.shape != (n,) or limits.shape != (n,):
            raise ValueError("Expected (N,3) points and two length-N distance arrays")
        if self.backend == "native":
            from trimesh.constants import tol

            # Filter against the root box and project without materializing
            # candidate coordinates, distance limits or masks in Python.
            closest, squared, ids, rows = _native.project(
                self.triangle_tree, points, limits, tol.zero, best
            )
            if not rows:
                return None
            return np.frombuffer(rows, dtype=np.int64), *_native_arrays(closest, squared, ids)

        lower = box_distances(self.bounds, points)
        candidate = np.flatnonzero((lower < best) & (lower <= limits))
        if not len(candidate):
            return None
        closest, distances, ids = self._rtree_query(
            points[candidate], np.minimum(best[candidate], limits[candidate]), cache, candidate
        )
        # Box overlap alone does not guarantee a projection within the radius.
        better = (distances < best[candidate]) & (distances <= limits[candidate])
        rows = candidate[better]
        if not len(rows):
            return None
        return rows, closest[better], distances[better], ids[better]

    def query(self, points, max_distance=None, *, cache=None):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Triangle query expects finite (N,3) points")
        if len(points) == 0:
            return np.empty((0, 3)), np.empty(0), np.empty(0, dtype=int)
        limits = None
        if max_distance is not None:
            limits = np.broadcast_to(np.asarray(max_distance, dtype=float), (len(points),))
            if np.any(limits < 0) or np.isnan(limits).any():
                raise ValueError("Distance limits must be nonnegative")
        if self.backend == "native":
            from trimesh.constants import tol

            # The hierarchy tightens each box as it encounters vertices
            # and reduces hits in the leaves, without point-face arrays.
            if limits is None:
                limits = np.full(len(points), np.inf)
            closest, squared, ids = _native.project(
                self.triangle_tree,
                np.ascontiguousarray(points),
                np.ascontiguousarray(limits),
                tol.zero,
            )
            return _native_arrays(closest, squared, ids)
        return self._rtree_query(points, limits, cache)

    def _rtree_query(self, points, limits, cache, source_rows=None):
        if limits is None:
            radii = self.vertex_tree.query(points)[0]
        else:
            # A vertex beyond every row's limit cannot tighten any box.
            # cKDTree reports infinity for a miss, including an exact tie
            # at the cutoff, so clipping still gives the same row radius.
            radii = self.vertex_tree.query(points, distance_upper_bound=limits.max())[0]
            np.minimum(radii, limits, out=radii)
        radii += 1e-10
        boxes = np.column_stack((points - radii[:, None], points + radii[:, None]))
        result = np.full_like(points, np.nan)
        distances = np.full(len(points), np.inf)
        triangle_ids = np.full(len(points), -1, dtype=int)
        cached = (
            cache.lookup(self, boxes, _PROJECTION_BATCH_PAIRS, source_rows)
            if cache is not None else None
        )
        if cached is None:
            batches = intersection_batches(self.triangle_tree, boxes, _PROJECTION_BATCH_PAIRS)
        else:
            batches = [(0, *cached.clip(self.triangles, boxes))]
        for first, faces, counts in batches:
            if len(faces) == 0:
                continue
            rows, closest, squared, ids = _project_batch(
                self.triangles, points, first, faces, counts
            )
            result[rows] = closest
            distances[rows] = np.sqrt(squared)
            triangle_ids[rows] = ids
        return result, distances, triangle_ids


def _project_batch(triangles, points, first, faces, counts):
    """Project one complete batch and release pair-sized arrays before the next."""
    from trimesh.triangles import closest_point

    rows = np.repeat(np.arange(first, first + len(counts)), counts)
    observed = points[rows]
    projected = closest_point(triangles.take(faces, axis=0), observed)
    delta = projected - observed
    np.square(delta, out=delta)
    squared = delta[:, 0] + delta[:, 1] + delta[:, 2]
    # Reduce each group in linear time; exact ties choose the lowest
    # face ID independently of candidate order and batch boundaries.
    batch_counts = counts[counts > 0]
    starts = np.r_[0, np.cumsum(batch_counts)[:-1]]
    minimum_squared = np.minimum.reduceat(squared, starts)
    if np.isnan(minimum_squared).any():
        raise ValueError("Undefined triangle projection")
    nearest = squared == np.repeat(minimum_squared, batch_counts)
    minimum_faces = np.minimum.reduceat(np.where(nearest, faces, np.iinfo(faces.dtype).max), starts)
    winners = nearest & (faces == np.repeat(minimum_faces, batch_counts))
    positions = np.arange(len(faces))
    best = np.minimum.reduceat(np.where(winners, positions, len(faces)), starts)
    return rows[best], projected[best], squared[best], faces[best]
