"""CPU pinhole depth rendering with nearest ray/triangle hits and self-occlusion.

This is a geometry simulator, not a photometric/physical RGB-D sensor model.
Camera coordinates follow OpenCV: +x right, +y down, +z forward. Rays pass
through integer pixel coordinates (cx/cy follow that same convention).
"""

import hashlib
import operator
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .geometry import inverse, pose, transform_points


@dataclass(frozen=True)
class Pinhole:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near: float = 0.1
    far: float = 5.0

    def __post_init__(self):
        if (
            self.width < 1
            or self.height < 1
            or min(self.fx, self.fy, self.near) <= 0
            or self.far <= self.near
        ):
            raise ValueError("Invalid pinhole image size, focal length or depth range")
        if not np.isfinite([self.fx, self.fy, self.cx, self.cy, self.near, self.far]).all():
            raise ValueError("Pinhole parameters must be finite")

    def rays(self):
        v, u = np.indices((self.height, self.width))
        return np.column_stack(
            ((u.ravel() - self.cx) / self.fx, (v.ravel() - self.cy) / self.fy, np.ones(u.size))
        )

    def unproject(self, depth):
        depth = np.asarray(depth, dtype=float)
        if depth.shape != (self.height, self.width):
            raise ValueError("Depth shape does not match pinhole image size")
        return (self.rays() * depth.ravel()[:, None]).reshape(self.height, self.width, 3)


def look_at(position, target, up=(0.0, 0.0, 1.0)):
    position, target, up = (
        np.asarray(position, dtype=float),
        np.asarray(target, dtype=float),
        np.asarray(up, dtype=float),
    )
    forward = target - position
    if np.linalg.norm(forward) < 1e-9:
        raise ValueError("Camera position and target must differ")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-9:
        raise ValueError("View direction must not be parallel to up")
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return pose(np.column_stack((right, down, forward)), position)


@dataclass
class DepthImage:
    depth: np.ndarray
    link_ids: np.ndarray
    normals_camera: np.ndarray
    link_names: list


@dataclass(eq=False, frozen=True)
class _RayGeometry:
    """Geometry used by the first-hit Embree query for a single pose."""

    vertices: np.ndarray
    faces: np.ndarray
    scale: float


def _world_geometry(surfaces, transforms):
    """Assemble triangles in link order without copying textures or mesh caches."""
    import trimesh

    if not surfaces:
        raise ValueError("Render at least one mesh")
    if any(s.mesh is None for s in surfaces):
        raise ValueError("Depth rendering requires triangle meshes")
    face_ends = np.cumsum([len(s.mesh.faces) for s in surfaces])
    if not face_ends[-1]:
        raise ValueError("Render at least one triangle")
    # Each axis is contiguous for the bound reductions and Embree scaling.
    vertices = np.empty((sum(len(s.mesh.vertices) for s in surfaces), 3), order="F")
    faces = np.empty((face_ends[-1], 3), dtype=np.int64)
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    vertex_start = face_start = 0
    for surface, face_end in zip(surfaces, face_ends, strict=True):
        mesh = surface.mesh
        matrix = transforms[surface.link]
        vertex_end = vertex_start + len(mesh.vertices)
        world = vertices[vertex_start:vertex_end]
        world[:] = trimesh.transform_points(mesh.vertices, matrix)
        local_faces = np.asarray(mesh.faces)
        if np.linalg.det(matrix[:3, :3]) < 0:
            local_faces = local_faces[:, ::-1]
        np.add(local_faces, vertex_start, out=faces[face_start:face_end])

        # Trimesh uses only referenced vertices for scale, but retains all
        # vertices when choosing the origin of the normalized Embree scene.
        referenced = mesh.referenced_vertices
        if not referenced.all():
            world = world[referenced]
        if len(world):
            lower = np.minimum(lower, world.min(axis=0))
            upper = np.maximum(upper, world.max(axis=0))
        vertex_start, face_start = vertex_end, face_end
    scale = float(((upper - lower) ** 2).sum() ** 0.5)
    if scale < trimesh.constants.tol.zero:
        scale = 1.0
    return _RayGeometry(vertices, faces, scale), face_ends


def _embree_hits(geometry, origins, directions):
    """Find first-hit IDs, then intersect only those triangle planes in float64."""
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    triangle_ids, ray_ids = RayMeshIntersector(geometry).intersects_id(
        origins, directions, multiple_hits=False
    )
    triangles = geometry.vertices[geometry.faces[triangle_ids]]
    normals, nondegenerate = trimesh.triangles.normals(triangles)
    ray_ids, triangle_ids = ray_ids[nondegenerate], triangle_ids[nondegenerate]
    hits, valid = trimesh.intersections.planes_lines(
        plane_origins=triangles[nondegenerate, 0],
        plane_normals=normals,
        line_origins=origins[ray_ids],
        line_directions=trimesh.util.unitize(directions[ray_ids]),
    )
    return hits, ray_ids[valid], triangle_ids[valid], normals[valid]


def _empty_image(shape):
    # The renderer and sparse cache must agree on all background bytes.
    return np.full(shape, np.nan), np.full(shape, -1, np.int32), np.full((*shape, 3), np.nan)


@dataclass
class _CachedImage:
    """Own clean pixels, optionally omitting the renderer's uniform background."""

    shape: tuple[int, int]
    fields: tuple[np.ndarray, ...]
    nbytes: int
    pixels: np.ndarray | None = None

    @classmethod
    def capture(cls, arrays, capacity):
        if not capacity:
            return None
        depth, labels, normals = arrays
        size = sum(a.nbytes for a in arrays)
        # Scattering sparse pixels costs more than copying a dense image.
        # Keep tiny and dense images whole. Empty views also stay dense so
        # they always consume budget and cannot accumulate without bound.
        if depth.size >= 256:
            visible = labels >= 0
            count = np.count_nonzero(visible)
            if 0 < count <= depth.size // 4:
                stored = count * (size // depth.size + np.dtype(np.intp).itemsize)
                if stored > capacity:
                    return None
                pixels = np.flatnonzero(visible)
                fields = (
                    depth.ravel()[pixels],
                    labels.ravel()[pixels],
                    normals.reshape(-1, 3)[pixels],
                )
                return cls(depth.shape, fields, stored, pixels)
        if size <= capacity:
            return cls(depth.shape, tuple(a.copy() for a in arrays), size)
        return None

    def restore(self):
        if self.pixels is None:
            return tuple(a.copy() for a in self.fields)
        depth, labels, normals = _empty_image(self.shape)
        depth.ravel()[self.pixels] = self.fields[0]
        labels.ravel()[self.pixels] = self.fields[1]
        normals.reshape(-1, 3)[self.pixels] = self.fields[2]
        return depth, labels, normals


class RenderCache:
    """Bounded reuse of clean first-hit images within one synthetic batch.

    Identify each image by the ordered local meshes, their transforms,
    the camera and backend. A hit skips building the posed triangle arrays.
    Count pixel arrays and their indices. Return independent copies so
    callers can edit images without affecting subsequent noise draws or fits.
    """

    def __init__(self, max_bytes):
        self.max_bytes = operator.index(max_bytes)
        if self.max_bytes < 0:
            raise ValueError("Render cache size must be nonnegative")
        self.retained_bytes = self.hits = self.misses = 0
        self._entries = OrderedDict()

    def _render(self, key, draw):
        if key in self._entries:
            self.hits += 1
            self._entries.move_to_end(key)
            return self._entries[key].restore()

        self.misses += 1
        arrays = draw()
        entry = _CachedImage.capture(arrays, self.max_bytes)
        if entry is not None:
            while self.retained_bytes + entry.nbytes > self.max_bytes:
                _, oldest = self._entries.popitem(last=False)
                self.retained_bytes -= oldest.nbytes
            self._entries[key] = entry
            self.retained_bytes += entry.nbytes
        return arrays


def render_depth(robot, q, surfaces, camera_pose, intrinsics, backend="embreex", *, cache=None):
    """Render first intersections of complete triangles, never sampled points.

    Meshes are two-sided; near/far are optical-axis depth, not ray range.
    The model contains only the surfaces explicitly passed by the caller.
    """
    # A public call may observe edited meshes, even when their identities
    # are unchanged. Only the private frame loop owns a fixed sequence.
    return _depth_renderer(robot, surfaces, camera_pose, intrinsics, backend, cache=cache)(q)


def _hash_array(digest, data):
    array = np.asarray(data)
    # Delimit both the constituent meshes and their vertex/face boundaries.
    digest.update(repr((array.shape, array.strides, array.dtype.str)).encode("ascii"))
    digest.update(np.ascontiguousarray(array))


def _depth_renderer(robot, surfaces, camera_pose, intrinsics, backend="embreex", *, cache=None):
    """Prepare a sequence with fixed local meshes, camera and intrinsics."""
    surfaces = tuple(surfaces)
    if cache is not None:
        scene = hashlib.sha256()
        _hash_array(scene, camera_pose)
        for surface in surfaces:
            mesh = surface.mesh
            if mesh is None:
                raise ValueError("Depth rendering requires triangle meshes")
            _hash_array(scene, mesh.vertices)
            _hash_array(scene, mesh.faces)
            _hash_array(scene, mesh.referenced_vertices)

    def render(q):
        transforms = robot.fk(q)

        def draw():
            geometry, ends = _world_geometry(surfaces, transforms)
            return _render_geometry(geometry, ends, camera_pose, intrinsics, backend)

        if cache is None:
            arrays = draw()
        else:
            # Joint values alone cannot distinguish altered joint origins,
            # fixed positions or mimic relationships. Hash the actual poses.
            digest = scene.copy()
            for surface in surfaces:
                _hash_array(digest, transforms[surface.link])
            arrays = cache._render((digest.digest(), intrinsics, backend), draw)
        return DepthImage(*arrays, [s.link for s in surfaces])

    return render


def _render_geometry(geometry, face_ends, camera_pose, intrinsics, backend):
    import trimesh

    directions = intrinsics.rays() @ camera_pose[:3, :3].T
    origins = np.repeat(camera_pose[None, :3, 3], len(directions), axis=0)
    if backend == "embreex":
        hits, ray_ids, triangle_ids, hit_normals = _embree_hits(geometry, origins, directions)
    elif backend == "rtree":
        from trimesh.ray.ray_triangle import RayMeshIntersector

        mesh = trimesh.Trimesh(vertices=geometry.vertices, faces=geometry.faces, process=False)
        hits, ray_ids, triangle_ids = RayMeshIntersector(mesh).intersects_location(
            origins, directions, multiple_hits=False
        )
        # Some R-tree versions return a flat empty array when all rays miss.
        hits = hits.reshape(-1, 3)
        hit_normals = mesh.face_normals[triangle_ids]
    else:
        raise ValueError("Choose embreex or rtree ray backend")
    points_camera = transform_points(inverse(camera_pose), hits)
    depth, labels, normals = _empty_image((len(directions),))
    valid = (points_camera[:, 2] >= intrinsics.near) & (points_camera[:, 2] <= intrinsics.far)
    ray_ids = ray_ids[valid]
    depth[ray_ids] = points_camera[valid, 2]
    labels[ray_ids] = np.searchsorted(face_ends, triangle_ids[valid], side="right")
    normals[ray_ids] = hit_normals[valid] @ camera_pose[:3, :3]
    shape = (intrinsics.height, intrinsics.width)
    return depth.reshape(shape), labels.reshape(shape), normals.reshape(*shape, 3)


@dataclass(frozen=True)
class DepthNoise:
    sigma_m: float = 0.0002
    dropout: float = 0.0
    outlier_fraction: float = 0.0
    outlier_sigma_m: float = 0.03
    quantization_m: float = 0.0
    scale_bias: float = 0.0
    quadratic_range: bool = False

    def __post_init__(self):
        if (
            min(self.sigma_m, self.outlier_sigma_m, self.quantization_m) < 0
            or not 0 <= self.dropout < 1
            or not 0 <= self.outlier_fraction < 1
            or self.scale_bias <= -1
        ):
            raise ValueError("Invalid noise, dropout or outlier settings")
        if not np.isfinite(
            [self.sigma_m, self.outlier_sigma_m, self.quantization_m, self.scale_bias]
        ).all():
            raise ValueError("Depth noise settings must be finite")


def corrupt_depth(depth, noise, rng):
    result = np.asarray(depth, dtype=float).copy()
    valid = np.isfinite(result) & (result > 0)
    z = result[valid]
    sigma = noise.sigma_m * (z**2 if noise.quadratic_range else np.ones_like(z))
    z = z * (1 + noise.scale_bias) + rng.normal(0, sigma)
    if noise.outlier_fraction:
        outliers = rng.random(len(z)) < noise.outlier_fraction
        z[outliers] += rng.normal(0, noise.outlier_sigma_m, outliers.sum())
    if noise.quantization_m:
        z = np.round(z / noise.quantization_m) * noise.quantization_m
    z[rng.random(len(z)) < noise.dropout] = np.nan
    z[z <= 0] = np.nan
    result[valid] = z
    return result


def depth_points(image, intrinsics, *, noise=None, seed=0, max_points=None):
    """Return points and pixel indices; perturb depth before unprojection."""
    rng = np.random.default_rng(seed)
    depth = image.depth if noise is None else corrupt_depth(image.depth, noise, rng)
    cloud = intrinsics.unproject(depth).reshape(-1, 3)
    pixels = np.flatnonzero(
        np.isfinite(cloud).all(axis=1)
        & (cloud[:, 2] >= intrinsics.near)
        & (cloud[:, 2] <= intrinsics.far)
    )
    if max_points is not None:
        if max_points < 1:
            raise ValueError("max_points must be positive")
        if len(pixels) > max_points:
            pixels = np.sort(rng.choice(pixels, max_points, replace=False))
    return cloud[pixels], pixels
