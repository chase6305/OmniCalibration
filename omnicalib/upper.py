"""Joint-offset/camera ICP and a wrist hand-eye baseline.

Meshes must be sampled by an adapter into link-local points and normals.
Correspondences are refreshed between solves, never differentiated through NN.
The upper fit proceeds through anchor initialization, alternating association
and fitting, refreshed diagnostics, local continuation, and camera retries.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .geometry import (
    _inverse_batch,
    _se3_log_batch,
    inverse,
    se3_exp,
    se3_pose_derivatives,
    transform_points,
    validate_transform,
)
from .kinematics import _batch_fk
from .observability import Diagnostics, analyze, jacobian
from .parameters import UpperParameters
from .proximity import CandidateCache, TriangleIndex, box_distances
from .residuals import residual_profile

DEFAULT_ROTATION_SIGMA = np.deg2rad(0.1)
_CANDIDATE_CACHE_BYTES = 8 * 1024**2
_KINEMATICS_CACHE_BYTES = 8 * 1024**2


def _sqrt_robust_weights(residual, loss, scale):
    z = (residual / scale) ** 2
    if loss == "linear":
        return np.ones_like(residual)
    if loss == "huber":
        return np.sqrt(np.minimum(1.0, 1 / np.maximum(np.sqrt(z), 1e-15)))
    if loss == "soft_l1":
        return (1 + z) ** (-0.25)
    if loss == "cauchy":
        return (1 + z) ** (-0.5)
    raise ValueError("Choose linear/huber/soft_l1/cauchy loss")


@dataclass
class Surface:
    """One link's local surface samples in meters, with unit outward normals."""

    link: str
    points: np.ndarray
    normals: np.ndarray
    mesh: object | None = None
    _triangle_index: object | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=float)
        self.normals = np.asarray(self.normals, dtype=float)
        if (
            self.points.shape != self.normals.shape
            or self.points.ndim != 2
            or self.points.shape[1] != 3
            or len(self.points) == 0
        ):
            raise ValueError("Surface points and normals must have shape (N, 3)")
        if not np.isfinite(self.points).all() or not np.isfinite(self.normals).all():
            raise ValueError("Surface coordinates must be finite")
        lengths = np.linalg.norm(self.normals, axis=1)
        if np.any(lengths == 0):
            raise ValueError("Surface normals must be nonzero")
        self.normals = self.normals / lengths[:, None]


@dataclass
class DepthFrame:
    """Synchronized joint angles (rad) and masked camera-frame points (m).

    fixed_positions holds known, per-frame states of uncalibrated joints.
    It does not add new estimated parameters.
    """

    q: np.ndarray
    points_camera: np.ndarray
    fixed_positions: dict | None = None

    def __post_init__(self):
        self.q = np.asarray(self.q, dtype=float)
        self.points_camera = np.asarray(self.points_camera, dtype=float)
        if self.q.ndim != 1 or not np.isfinite(self.q).all():
            raise ValueError("Frame joint states must be a finite 1D vector")
        if (
            self.points_camera.ndim != 2
            or self.points_camera.shape[1] != 3
            or not np.isfinite(self.points_camera).all()
        ):
            raise ValueError("Frame points must be finite camera coordinates (N,3)")
        if self.fixed_positions is not None and not all(
            np.isfinite(v) for v in self.fixed_positions.values()
        ):
            raise ValueError("Per-frame fixed joint states must be finite")


def _frame_fk(robot, frame, offsets, with_jacobian=False):
    function = robot.fk_with_jacobian if with_jacobian else robot.fk
    if frame.fixed_positions:
        if not hasattr(robot, "fixed_positions"):
            raise ValueError("Per-frame uncalibrated states require a selected-joint model")
        return function(frame.q + offsets, fixed_positions=frame.fixed_positions)
    return function(frame.q + offsets)


class _FrameKinematics:
    """Share one set of link poses and screws across consecutive ICP phases."""

    def __init__(self, robot, frames, *, eager_jacobian=True):
        self.robot, self.frames = robot, frames
        self.eager_jacobian = eager_jacobian
        self.batch = None
        self.offsets = self.screws = None
        # Fall back to streaming when retaining every frame would be costly.
        width = len(robot.active_names)
        records = len(frames) * (len(getattr(robot, "joints", ())) + 1)
        matrix_bytes = records * (16 + 6 * width) * np.dtype(float).itemsize
        if len(frames) >= 2 and matrix_bytes <= _KINEMATICS_CACHE_BYTES:
            fixed = [frame.fixed_positions for frame in frames]
            self.batch = _batch_fk(robot, fixed_positions=fixed if any(fixed) else None)
        if self.batch is not None:
            self.q = np.stack([frame.q for frame in frames])

    def __call__(self, offsets, with_jacobian=False):
        if self.batch is None:
            return (_frame_fk(self.robot, f, offsets, with_jacobian) for f in self.frames)
        changed = self.offsets is None or not np.array_equal(self.offsets, offsets)
        if changed or (with_jacobian and self.screws is None):
            # Analytic ICP reuses screws from the matching step. Numerical
            # perturbations only need poses until whitening or diagnostics.
            if with_jacobian or self.eager_jacobian:
                transforms, screws = self.batch(self.q + offsets, with_jacobians=True)
                self.screws = [{k: s[i] for k, s in screws.items()} for i in range(len(self.q))]
            else:
                transforms = self.batch(self.q + offsets)
                self.screws = None
            self.poses = [{k: t[i] for k, t in transforms.items()} for i in range(len(self.q))]
            self.offsets = offsets.copy()
        return zip(self.poses, self.screws, strict=True) if with_jacobian else self.poses


@dataclass
class UpperResult:
    """Raw candidate and evidence for a later all-or-nothing proposal.

    offsets are radians; correction is the right-composed camera Lie vector
    [v (m), w (rad)]. success describes the final inner solver, while converged
    describes outer ICP stability. Neither alone makes a correction acceptable.
    history contains the selected primary fit and any successful continuation;
    initialization retains failed continuation traces and camera retry summaries.
    """

    offsets: np.ndarray
    chest_transform: np.ndarray
    correction: np.ndarray
    diagnostics: Diagnostics
    rms_m: float
    correspondences: int
    success: bool
    iterations: int
    history: list
    converged: bool
    rejection_fraction: float
    at_bounds: bool
    frame_matches: list
    link_matches: dict
    initialization: dict
    quality_passed: bool
    quality: dict
    estimate_camera: bool = True
    estimate_depth_scale: bool = False
    depth_scale: float = 1.0
    residual_profile: dict = field(default_factory=dict)
    all_inner_success: bool = True


@dataclass
class _MatchGroup:
    """A fixed association, with source rows when produced by frame matching."""

    link: str
    local_points: np.ndarray
    local_normals: np.ndarray
    observed: np.ndarray
    rows: np.ndarray | None = None


def _sum_xyz(values):
    """Sum the last three coordinates in their original order."""
    return values[..., 0] + values[..., 1] + values[..., 2]


def _cross_rows(a, b):
    """Cross products for equal length (n, 3) arrays."""
    x, y, z = a.T
    u, v, w = b.T
    result = np.empty_like(a)
    result[:, 0] = y * w - z * v
    result[:, 1] = z * u - x * w
    result[:, 2] = x * v - y * u
    return result


def _camera_batches(groups):
    """Share camera work across adjacent links while preserving the original row order.

    Keep singletons separate since BLAS can round matrix-vector and matrix-matrix
    products differently. Stop combining groups at 4096 rows to limit the six
    camera perturbations' workspace. A single large group stays intact.
    """
    batches, block = [], []
    count = 0
    for group in groups:
        size = len(group.observed)
        if block and (count == 1 or size == 1 or count + size > 4096):
            batches.append(block)
            block, count = [], 0
        block.append((group, slice(count, count + size)))
        count += size
    if block:
        batches.append(block)
    for block in batches:
        points = [group.observed for group, _ in block]
        yield points[0] if len(points) == 1 else np.concatenate(points), block


class _UpperObjective:
    """Analytic joint Jacobian; only six camera coordinates use tiny FD matrices.

    If a link's spatial twist is [v,w], differentiating n dot (p_camera-p_link)
    gives -n dot v + (n cross p_camera) dot w. Both point and normal rotate;
    dropping the latter term is an incorrect Jacobian away from zero residual.
    """

    def __init__(
        self,
        robot,
        matches,
        nominal,
        sigma,
        estimate_camera,
        encoder_sigma_rad=None,
        estimate_depth_scale=False,
        point_noise_model="isotropic",
        axial_floor_fraction=0.25,
        axial_range_power=0.0,
        kinematics=None,
    ):
        self.matches, self.nominal = matches, nominal
        self.sigma, self.estimate_camera = sigma, estimate_camera
        self.n = len(robot.active_names)
        self.layout = UpperParameters(self.n, estimate_camera, estimate_depth_scale)
        self._cached_x = None
        self._whiteners = None
        self._kinematics = kinematics or _FrameKinematics(robot, [f for f, _ in matches])
        self._frame_counts = [sum(len(g.observed) for g in groups) for _, groups in matches]
        self._blocks = [list(_camera_batches(groups)) for _, groups in matches]
        self._independent = (
            robot.calibration_independent_links()
            if hasattr(robot, "calibration_independent_links")
            else set()
        )
        self.encoder_sigma_rad = encoder_sigma_rad
        self.point_noise_model = point_noise_model
        self.axial_floor_fraction = axial_floor_fraction
        self.axial_range_power = axial_range_power
        self._point_factors = None

    def initialize_whitening(self, x):
        """Freeze diagonal depth and frame-shared encoder covariance."""
        if self.point_noise_model == "axial":
            from .noise import axial_plane_factors

            camera = self.nominal @ se3_exp(self.layout.camera_correction(x))
            factors = []
            poses = self._kinematics(x[: self.n])
            for (_, groups), transforms in zip(self.matches, poses, strict=True):
                for group in groups:
                    normals = group.local_normals @ transforms[group.link][:3, :3].T
                    factors.append(
                        axial_plane_factors(
                            group.observed,
                            normals,
                            camera[:3, :3],
                            self.layout.depth_scale(x),
                            self.axial_floor_fraction,
                            self.axial_range_power,
                        )
                    )
            self._point_factors = np.concatenate(factors)
        if self.encoder_sigma_rad is None or not np.any(self.encoder_sigma_rad):
            return
        from .noise import LowRankWhitener

        self._evaluate(x)
        self._whiteners = None
        diagonal_jacobian = self._whiten(self._cached_jacobian)
        self._whiteners = []
        offset = 0
        for count in self._frame_counts:
            self._whiteners.append(
                LowRankWhitener.from_jacobian(
                    diagonal_jacobian[offset : offset + count, : self.n], self.encoder_sigma_rad
                )
            )
            offset += count

    def _whiten(self, values):
        # Maintain a single independent output, even when both noise models
        # apply. Each frame occupies its own contiguous interval.
        if self._point_factors is None:
            result = values.copy()
        else:
            divisor = self._point_factors if values.ndim == 1 else self._point_factors[:, None]
            result = values / divisor
        if self._whiteners is not None:
            offset = 0
            for count, whitener in zip(self._frame_counts, self._whiteners, strict=True):
                rows = slice(offset, offset + count)
                result[rows] = whitener.apply(result[rows])
                offset += count
        return result

    def _evaluate(self, x, *, with_jacobian=True):
        if self._cached_x is not None and np.array_equal(x, self._cached_x):
            if not with_jacobian or self._cached_jacobian is not None:
                return
        correction = self.layout.camera_correction(x)
        depth_scale = self.layout.depth_scale(x)
        camera = self.nominal @ se3_exp(correction)
        if with_jacobian and self.estimate_camera:
            camera_derivatives = se3_pose_derivatives(self.nominal, correction)
            rotation_derivatives = camera_derivatives[3:, :, :3].transpose(0, 2, 1)
            translation_derivatives = camera_derivatives[:, None, :, 3]
        total = sum(self._frame_counts)
        errors = np.empty(total)
        jacobian = np.empty((total, self.layout.size)) if with_jacobian else None
        start = 0
        states = self._kinematics(x[: self.n], with_jacobian=with_jacobian)
        for batches, state in zip(self._blocks, states, strict=True):
            if with_jacobian:
                transforms, screws = state
            else:
                transforms = state
            for points, groups in batches:
                rows = slice(start, start + len(points))
                start = rows.stop
                corrected_observed = points * depth_scale
                observed = transform_points(camera, corrected_observed)
                model = np.empty_like(observed)
                normals = np.empty_like(observed)
                for group, local in groups:
                    t = transforms[group.link]
                    rotation = t[:3, :3].T
                    np.matmul(group.local_points, rotation, out=model[local])
                    model[local] += t[:3, 3]
                    np.matmul(group.local_normals, rotation, out=normals[local])

                errors[rows] = _sum_xyz(normals * (observed - model))
                if not with_jacobian:
                    continue
                cross = None
                block = jacobian[rows, : self.n]
                for group, local in groups:
                    if group.link in self._independent:
                        block[local].fill(0.0)
                        continue
                    if cross is None:
                        cross = _cross_rows(normals, observed)
                    s = screws[group.link]
                    block[local] = -normals[local] @ s[:3] + cross[local] @ s[3:]
                if self.estimate_camera:
                    # Translation perturbations shift every point equally.
                    # Only the three rotations need point-matrix products.
                    displacement = np.empty((6, len(points), 3))
                    displacement[:3] = translation_derivatives[:3]
                    np.matmul(corrected_observed, rotation_derivatives, out=displacement[3:])
                    displacement[3:] += translation_derivatives[3:]
                    displacement *= normals
                    jacobian[rows, self.layout.camera_slice] = _sum_xyz(displacement).T
                if self.layout.scale:
                    jacobian[rows, self.layout.scale_index] = _sum_xyz(
                        normals * (observed - camera[:3, 3])
                    )
        errors /= self.sigma
        if with_jacobian:
            jacobian /= self.sigma
        self._cached_x = np.asarray(x).copy()
        self._cached_residual = errors
        self._cached_jacobian = jacobian

    def fun(self, x):
        self._evaluate(x)
        # least_squares scales robust-loss Jacobians in place: never expose cache.
        return self._whiten(self._cached_residual)

    def residual_only(self, x):
        """Skip analytic derivatives for finite differences and damped step reports."""
        self._evaluate(x, with_jacobian=False)
        return self._whiten(self._cached_residual)

    def jac(self, x):
        self._evaluate(x)
        return self._whiten(self._cached_jacobian)

    def raw_residual(self, x):
        self._evaluate(x, with_jacobian=False)
        return self._cached_residual.copy()


def _match_triangles(
    surfaces,
    transforms,
    observed,
    distance,
    surface_distance_normals,
    previous,
    anchor_links,
    cache,
):
    """Use the last projected points only to bound a fresh nearest-surface search."""
    count = len(observed)
    best_distance = np.full(count, distance, dtype=float)
    limits = best_distance.copy()
    for group in previous:
        if group.rows is None:
            continue
        # The old point is still on this link after the robot moves. Its
        # current distance bounds the nearest point across *all* links.
        moved = transform_points(transforms[group.link], group.local_points)
        separation = np.linalg.norm(observed[group.rows] - moved, axis=1)
        limits[group.rows] = np.fmin(distance, separation + 1e-10)

    best_surface = np.full(count, -1, dtype=int)
    best_points, best_normals = np.zeros((count, 3)), np.zeros((count, 3))
    directions = np.zeros_like(best_points) if surface_distance_normals else None

    if anchor_links is not None:
        # During camera initialization only anchors contribute residuals.
        # Still let moving links compete for every potential anchor point.
        eligible = np.zeros(count, dtype=bool)
        for surface in surfaces:
            if surface.link in anchor_links:
                local = transform_points(inverse(transforms[surface.link]), observed)
                eligible |= box_distances(surface.mesh.bounds, local) < distance
        best_distance[~eligible] = 0.0

    def search(radii, candidate_cache=None, subset=None):
        points, best = observed, best_distance
        if subset is not None:
            points, best = observed[subset], best_distance[subset]
            if len(points) == 1 and count > 1:
                # A singleton would switch BLAS from a matrix product to a
                # vector product and can change the final projection by an ulp.
                points = points.repeat(2, axis=0)
        for i, surface in enumerate(surfaces):
            if surface._triangle_index is None:
                surface._triangle_index = TriangleIndex(surface.mesh)
            index = surface._triangle_index
            local = transform_points(inverse(transforms[surface.link]), points)[: len(best)]
            hits = index.improvements(local, best, radii, cache=candidate_cache)
            if hits is None:
                continue
            rows, closest, distances, triangle = hits
            best[rows] = distances
            original = rows if subset is None else subset[rows]
            best_surface[original] = i
            best_points[original] = closest
            best_normals[original] = index.normals[triangle]
            if directions is not None:
                directions[original] = local[rows] - closest
        if subset is not None:
            best_distance[subset] = best

    if anchor_links is None:
        search(limits, cache)
    else:
        search(limits[eligible], subset=np.flatnonzero(eligible))
    # A numerically optimistic bound must never drop an observation. Unmatched
    # rows searched at the original gate already have a definitive result.
    retry = np.flatnonzero(best_distance > limits)
    if len(retry):
        search(np.full(len(retry), distance), subset=retry)
    # Normalize the final winner once, after any competition and retries.
    # Its link-local Euclidean distance was already computed by the query.
    if directions is not None:
        valid = (best_surface >= 0) & (best_distance > 1e-10)
        sign = np.where(_sum_xyz(best_normals * directions) < 0, -1.0, 1.0)
        best_normals[valid] = directions[valid] / best_distance[valid, None] * sign[valid, None]
    return best_distance, best_surface, best_points, best_normals


def _trim_limit(distances, fraction):
    """Linear quantile for one nonempty group of finite match distances."""
    q = 1 - fraction
    if not isinstance(q, float):
        return np.quantile(distances, q)
    rank = (len(distances) - 1) * q
    lower = int(rank)
    weight = rank - lower
    if not weight:
        return np.partition(distances, lower)[lower]
    ordered = np.partition(distances, (lower, lower + 1))
    a, b = ordered[lower], ordered[lower + 1]
    # Interpolate from the closer endpoint as in np.quantile. Rounding to b
    # can keep an additional group of tied observations at the threshold.
    if weight < 0.5:
        return a + (b - a) * weight
    return b - (b - a) * (1 - weight)


def _match_frame(
    robot,
    surfaces,
    frame,
    offsets,
    camera,
    distance,
    matching,
    trim_fraction,
    surface_distance_normals=True,
    trim_scope="link",
    depth_scale=1.0,
    *,
    previous=(),
    anchor_links=None,
    cache=None,
    transforms=None,
):
    """Match in link-local coordinates so full meshes stay static and indexed."""
    if transforms is None:
        transforms = _frame_fk(robot, frame, offsets)
    observed = transform_points(camera, frame.points_camera * depth_scale)
    if matching == "sampled":
        count = len(observed)
        best_distance = np.full(count, distance)
        best_surface = np.full(count, -1, dtype=int)
        best_points, best_normals = np.zeros((count, 3)), np.zeros((count, 3))
        model = np.concatenate([transform_points(transforms[s.link], s.points) for s in surfaces])
        distances, indices = cKDTree(model).query(observed)
        starts = np.r_[0, np.cumsum([len(s.points) for s in surfaces])]
        selected = np.flatnonzero(distances < distance)
        sid = np.searchsorted(starts[1:], indices[selected], side="right")
        for i, surface in enumerate(surfaces):
            mask = sid == i
            rows = selected[mask]
            local_indices = indices[rows] - starts[i]
            best_surface[rows], best_distance[rows] = i, distances[rows]
            best_points[rows] = surface.points[local_indices]
            best_normals[rows] = surface.normals[local_indices]
    else:
        best_distance, best_surface, best_points, best_normals = _match_triangles(
            surfaces,
            transforms,
            observed,
            distance,
            surface_distance_normals,
            previous,
            anchor_links,
            cache,
        )
    retained = best_surface >= 0
    if trim_fraction and trim_scope == "frame" and retained.any():
        retained &= best_distance <= _trim_limit(best_distance[retained], trim_fraction)
    groups = []
    for i, surface in enumerate(surfaces):
        rows = np.flatnonzero(retained & (best_surface == i))
        # Preserve each represented link and do not hard-trim tiny groups.
        if trim_fraction and trim_scope == "link" and len(rows) >= 10:
            distances = best_distance[rows]
            rows = rows[distances <= _trim_limit(distances, trim_fraction)]
        if len(rows):
            groups.append(
                _MatchGroup(
                    surface.link,
                    best_points[rows],
                    best_normals[rows],
                    frame.points_camera[rows],
                    rows,
                )
            )
    return groups


def model_cloud(robot, q, surfaces):
    transforms = robot.fk(q)
    points, normals = [], []
    for surface in surfaces:
        t = transforms[surface.link]
        points.append(transform_points(t, surface.points))
        normals.append(surface.normals @ t[:3, :3].T)
    return np.concatenate(points), np.concatenate(normals)


def _valid_candidate(candidate: UpperResult, parameter_count: int) -> bool:
    """Require all fit gates before selecting a continuation or camera retry."""
    return (
        candidate.success
        and candidate.converged
        and candidate.quality_passed
        and not candidate.at_bounds
        and candidate.diagnostics.rank == parameter_count
        and all(candidate.diagnostics.supported)
    )


def _continue_local_fit(result: UpperResult, x, restart_arguments) -> UpperResult | None:
    """Refine one supported basin; retain its trace even if refinement fails."""
    initialization = result.initialization
    outer_iterations = restart_arguments["outer_iterations"]
    continuation_iterations = restart_arguments["continuation_iterations"]
    step_relaxation = restart_arguments["step_relaxation"]
    options = {
        **restart_arguments,
        "initial": x.copy(),
        "outer_iterations": outer_iterations
        if continuation_iterations is None
        else continuation_iterations,
        "allow_restarts": False,
        "local_continuation": False,
        "initialize_camera": False,
        "step_relaxation": min(step_relaxation, 0.25),
        "trim_start_iteration": 0,
        "axial_start_iteration": 0,
    }
    try:
        trial = calibrate_upper(**options)
    except ValueError as error:
        trial = None
        initialization["local_continuation"] = {
            "used": True,
            "converged": False,
            "error": str(error),
            "primary_iterations": result.iterations,
            "primary_history": result.history,
        }
    if trial is not None:
        initialization["local_continuation"] = {
            "used": True,
            "converged": trial.converged,
            "primary_iterations": result.iterations,
            "primary_history": result.history,
            "continuation_history": trial.history,
            "quality_passed": trial.quality_passed,
        }
    if trial is not None and _valid_candidate(trial, len(x)):
        trial.all_inner_success = result.all_inner_success and trial.all_inner_success
        trial.history = [dict(row, phase="primary") for row in result.history] + [
            dict(row, phase="local_continuation") for row in trial.history
        ]
        trial.iterations += result.iterations
        trial.initialization = dict(initialization)
        return trial
    return None


def _retry_camera_fit(
    result: UpperResult, x, bounds, chest_nominal, restart_arguments
) -> UpperResult:
    """Try neighboring camera basins without reading synthetic scoring truth."""
    n = len(result.offsets)
    initialization = result.initialization
    restart_translation_m = restart_arguments["restart_translation_m"]
    center = np.r_[np.zeros(n), initialization.get("nuisance_correction", x[n:])]
    attempts = []
    best = result

    for root_direction in np.eye(3)[[2, 0, 1]]:
        direction = chest_nominal[:3, :3].T @ root_direction
        for sign in (1.0, -1.0):
            candidate = center.copy()
            candidate[n : n + 3] += sign * restart_translation_m * direction
            candidate = np.clip(candidate, -np.nextafter(bounds, 0.0), np.nextafter(bounds, 0.0))
            options = {
                **restart_arguments,
                "initial": candidate,
                "allow_restarts": False,
                "initialize_camera": False,
            }
            try:
                trial = calibrate_upper(**options)
            except ValueError as error:
                attempts.append(
                    {
                        "root_translation_direction": (root_direction * sign).tolist(),
                        "error": str(error),
                    }
                )
                continue
            attempts.append(
                {
                    "root_translation_direction": (root_direction * sign).tolist(),
                    "normalized_rms": trial.quality["normalized_rms"],
                    "converged": trial.converged,
                    "quality_passed": trial.quality_passed,
                }
            )
            trial_valid = _valid_candidate(trial, len(x))
            best_valid = _valid_candidate(best, len(x))
            if (trial_valid and not best_valid) or (
                trial_valid == best_valid
                and trial.quality["normalized_rms"] < best.quality["normalized_rms"]
            ):
                best = trial
            if _valid_candidate(best, len(x)):
                break
        if _valid_candidate(best, len(x)):
            break
    primary = dict(initialization)
    best.initialization = {
        **best.initialization,
        "primary_initialization": primary,
        "restart_attempts": attempts,
    }
    result = best
    return result


def _initialize_camera(
    robot,
    surfaces,
    match_frames,
    chest_nominal,
    x,
    layout,
    bounds,
    *,
    sigma,
    correspondence_distance,
    robust_scale,
    estimate_depth_scale,
    axial_floor_fraction,
    axial_range_power,
):
    """Fit camera directions constrained by geometry independent of joint zeros.

    This updates x in place and adds no prior to the final joint/camera fit.
    Unobservable anchor directions remain at their supplied initial values.
    """
    n = layout.joints
    initialization = {"used": False, "reason": "disabled or no independent geometry"}
    independent = robot.calibration_independent_links()
    if any(surface.link in independent for surface in surfaces):
        anchor_robot = robot._for_links(independent) if hasattr(robot, "_for_links") else robot
        for camera_iteration in range(4):
            anchor_matches = [
                (frame, [group for group in groups if group.link in independent])
                for frame, groups in match_frames(x, correspondence_distance, 0.0, independent)
            ]
            count = sum(len(g.observed) for _, groups in anchor_matches for g in groups)
            if count < 6:
                break
            anchor = _UpperObjective(
                anchor_robot,
                anchor_matches,
                chest_nominal,
                sigma=sigma,
                estimate_camera=True,
                estimate_depth_scale=estimate_depth_scale,
                point_noise_model="isotropic",
                axial_floor_fraction=axial_floor_fraction,
                axial_range_power=axial_range_power,
            )
            anchor.initialize_whitening(x)
            j = anchor.jac(x)[:, n:]
            _, s, vt = np.linalg.svd(j, full_matrices=False)
            rank = int(np.count_nonzero(s > max(s[0] * 1e-5, 1e-8)))
            if rank == 0:
                break
            basis = vt[:rank].T
            start = x[n:].copy()

            def expand(z, start=start, basis=basis):
                return np.r_[np.zeros(n), start + basis @ z]

            fit_camera = least_squares(
                lambda z, anchor=anchor, expand=expand: anchor.fun(expand(z)),
                np.zeros(rank),
                jac=lambda z, anchor=anchor, expand=expand, basis=basis: (
                    anchor.jac(expand(z))[:, n:] @ basis
                ),
                loss="huber",
                f_scale=robust_scale,
                max_nfev=40,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-8,
            )
            if not fit_camera.success:
                break
            limit = np.nextafter(bounds[n:], 0.0)
            x[n:] = np.clip(start + basis @ fit_camera.x, -limit, limit)
            initialization = {
                "used": True,
                "reason": "independent model geometry",
                "anchor_matches": count,
                "local_rank": rank,
                "iterations": camera_iteration + 1,
                "camera_correction": layout.camera_correction(x).tolist(),
                "nuisance_correction": x[n:].tolist(),
            }
            if np.max(np.abs(basis @ fit_camera.x)) < 1e-6:
                break
    return initialization


def calibrate_upper(
    robot,
    surfaces,
    frames,
    chest_nominal,
    *,
    sigma=0.001,
    correspondence_distance=0.03,
    outer_iterations=12,
    robust_scale=2.0,
    estimate_camera=True,
    estimate_depth_scale=False,
    depth_scale_log_bound=0.05,
    max_sigma=None,
    matching="sampled",
    trim_fraction=0.0,
    initial=None,
    max_nfev=80,
    offset_bound_deg=10.0,
    camera_bound=None,
    jacobian_mode="analytic",
    parameter_scale=None,
    convergence_tolerance=None,
    convergence_patience=2,
    trim_start_iteration=0,
    distance_schedule=None,
    distance_schedule_trigger="stable",
    uncertainty_step_fraction=0.0,
    encoder_sigma_rad=None,
    loss="huber",
    initialize_camera=True,
    surface_distance_normals=True,
    max_normalized_rms=2.0,
    allow_restarts=True,
    local_continuation=True,
    continuation_iterations=None,
    restart_translation_m=0.015,
    trim_scope="link",
    step_relaxation=1.0,
    relaxation_step_ratio=20.0,
    point_noise_model="isotropic",
    axial_floor_fraction=0.25,
    axial_range_power=0.0,
    axial_start_iteration=2,
    max_rejection_fraction=0.2,
) -> UpperResult:
    """Fit joint zeros and a right-composed camera correction, paper (4)-(5).

    Choose sampled points or exact triangles via the native hierarchy or R-tree.
    The caller must mask depth to the robot before calling. Full triangle
    matching is independent of the points used to generate observations.

    Joint offsets use radians; points, sigma and distance gates use meters.
    chest_nominal maps optical camera coordinates into the robot root frame.
    The camera result is chest_nominal @ Exp([v, w]); depth_scale, if estimated,
    multiplies raw camera points before applying that transform.

    outer_iterations limits one ICP stage, not the whole workflow. An eligible
    candidate may continue once, capped by continuation_iterations if supplied;
    camera retries can each have their own continuation. Convergence checks the
    full proposed step before relaxation. Failed candidates remain reportable.
    """
    restart_arguments = locals().copy()
    if continuation_iterations is not None and (
        isinstance(continuation_iterations, bool)
        or not isinstance(continuation_iterations, (int, np.integer))
        or not 1 <= continuation_iterations <= outer_iterations
    ):
        raise ValueError("Continuation iterations must be an integer in [1, outer_iterations]")
    if not 0 <= max_rejection_fraction < 1:
        raise ValueError("Maximum correspondence rejection fraction must be in [0,1)")
    if point_noise_model not in ("isotropic", "axial"):
        raise ValueError("Choose isotropic or axial point noise")
    if axial_start_iteration < 0:
        raise ValueError("Axial covariance start iteration must be nonnegative")
    if (
        not np.isfinite([axial_floor_fraction, axial_range_power]).all()
        or axial_floor_fraction <= 0
        or not 0 <= axial_range_power <= 2
    ):
        raise ValueError("Axial noise requires a positive floor and range power in [0,2]")
    if not np.isfinite(step_relaxation) or not 0 < step_relaxation <= 1:
        raise ValueError("Step relaxation must be in (0,1]")
    if relaxation_step_ratio <= 0 or np.isnan(relaxation_step_ratio):
        raise ValueError("Relaxation activation ratio must be positive")
    n = len(robot.active_names)
    if (
        max_normalized_rms <= 0
        or np.isnan(max_normalized_rms)
        or not np.isfinite(restart_translation_m)
        or restart_translation_m <= 0
    ):
        raise ValueError("Residual quality limit and restart translation must be positive")
    _sqrt_robust_weights(np.zeros(1), loss, robust_scale)
    joint_types = {j.name: j.kind for j in robot.joints}
    if any(joint_types[name] not in ("revolute", "continuous") for name in robot.active_names):
        raise ValueError(
            "Upper zero-offset calibration supports angular joints; freeze prismatic joints"
        )
    if (
        not np.isfinite([sigma, correspondence_distance, robust_scale, offset_bound_deg]).all()
        or min(sigma, correspondence_distance, robust_scale, offset_bound_deg) <= 0
        or outer_iterations < 1
    ):
        raise ValueError("Invalid ICP noise/distance/iteration parameters")
    if not frames or not surfaces:
        raise ValueError("Frames and surfaces must be nonempty")
    if hasattr(robot, "_for_links"):
        robot = robot._for_links(surface.link for surface in surfaces)
    if matching not in ("sampled", "triangle") or not 0 <= trim_fraction < 1:
        raise ValueError("Choose sampled/triangle matching and 0 <= trim_fraction < 1")
    if trim_scope not in ("link", "frame"):
        raise ValueError("Choose per-link or per-frame trimming")
    if trim_start_iteration < 0:
        raise ValueError("Trim start iteration must be nonnegative")
    if not np.isfinite(uncertainty_step_fraction) or uncertainty_step_fraction < 0:
        raise ValueError("Uncertainty stopping fraction must be finite and nonnegative")
    schedule = np.array(
        [correspondence_distance] if distance_schedule is None else distance_schedule, dtype=float
    )
    if (
        schedule.ndim != 1
        or len(schedule) == 0
        or not np.isfinite(schedule).all()
        or np.any(schedule <= 0)
    ):
        raise ValueError("Distance schedule must contain positive finite distances")
    if distance_schedule_trigger not in ("stable", "iteration"):
        raise ValueError("Choose stable or iteration distance schedule trigger")
    if np.any(np.diff(schedule) > 0):
        raise ValueError("Coarse-to-fine distance limits must be nonincreasing")
    if matching == "triangle" and any(s.mesh is None for s in surfaces):
        raise ValueError("Triangle matching requires a mesh for every surface")
    if jacobian_mode not in ("analytic", "numeric"):
        raise ValueError("Choose analytic or numeric Jacobian")
    if any(len(frame.q) != n for frame in frames):
        raise ValueError("Frame joint dimensions do not match selected joints")
    chest_nominal = validate_transform(chest_nominal, "nominal camera transform")
    layout = UpperParameters(n, estimate_camera, estimate_depth_scale)
    parameter_count = layout.size
    if parameter_count == 0:
        raise ValueError("Select at least one parameter to estimate")
    x = np.zeros(parameter_count) if initial is None else np.asarray(initial, dtype=float)
    if x.shape != (parameter_count,) or not np.isfinite(x).all():
        raise ValueError("Initial parameter vector has invalid shape/values")
    bounds = layout.bounds(np.deg2rad(offset_bound_deg), camera_bound, depth_scale_log_bound)
    if bounds.shape != x.shape or np.any(bounds <= 0) or np.isnan(bounds).any():
        raise ValueError("Camera bounds must be six positive values in m/rad")
    if estimate_depth_scale and not np.isfinite(depth_scale_log_bound):
        raise ValueError("Depth scale log bound must be positive and finite")
    tolerance = layout.tolerances()
    if convergence_tolerance is not None:
        tolerance = np.broadcast_to(np.asarray(convergence_tolerance, dtype=float), x.shape)
    if np.any(tolerance <= 0) or not np.isfinite(tolerance).all() or convergence_patience < 1:
        raise ValueError("Require positive convergence tolerances and patience")

    def correction(parameters):
        return layout.camera_correction(parameters)

    # Keep only the latest groups for each frame in this solve. Camera
    # retries and local continuations start with their own search state.
    previous = [() for _ in frames]
    kinematics = _FrameKinematics(robot, frames, eager_jacobian=jacobian_mode == "analytic")
    caches = [
        CandidateCache(_CANDIDATE_CACHE_BYTES // len(frames)) if matching == "triangle" else None
        for _ in frames
    ]

    def match_frames(parameters, distance, active_trim, anchor_links=None):
        camera = chest_nominal @ se3_exp(correction(parameters))
        matches = []
        poses = kinematics(parameters[:n])
        for i, (frame, transforms) in enumerate(zip(frames, poses, strict=True)):
            groups = _match_frame(
                robot,
                surfaces,
                frame,
                parameters[:n],
                camera,
                distance,
                matching,
                active_trim,
                surface_distance_normals,
                trim_scope,
                layout.depth_scale(parameters),
                previous=previous[i],
                anchor_links=anchor_links,
                cache=caches[i] if anchor_links is None and previous[i] else None,
                transforms=transforms,
            )
            if matching == "triangle":
                previous[i] = groups
            matches.append((frame, groups))
        return matches

    initialization = {"used": False, "reason": "disabled or no independent geometry"}
    if initialize_camera and estimate_camera and initial is None:
        initialization = _initialize_camera(
            robot,
            surfaces,
            match_frames,
            chest_nominal,
            x,
            layout,
            bounds,
            sigma=sigma,
            correspondence_distance=schedule[0],
            robust_scale=robust_scale,
            estimate_depth_scale=estimate_depth_scale,
            axial_floor_fraction=axial_floor_fraction,
            axial_range_power=axial_range_power,
        )

    def correspondences(parameters, iteration, schedule_level):
        active_trim = trim_fraction if iteration >= trim_start_iteration else 0.0
        matches = match_frames(parameters, schedule[schedule_level], active_trim)
        if sum(len(g.observed) for _, groups in matches for g in groups) < len(x):
            raise ValueError("Insufficient ICP correspondences; check initial pose and masks")
        return matches

    all_success = True
    history = []
    converged = False
    stable_iterations = 0
    active_level = 0
    for iteration in range(outer_iterations):
        schedule_level = (
            min(iteration, len(schedule) - 1)
            if distance_schedule_trigger == "iteration"
            else active_level
        )
        matches = correspondences(x, iteration, schedule_level)
        objective = _UpperObjective(
            robot,
            matches,
            chest_nominal,
            kinematics=kinematics,
            sigma=sigma,
            estimate_camera=estimate_camera,
            encoder_sigma_rad=encoder_sigma_rad,
            estimate_depth_scale=estimate_depth_scale,
            point_noise_model=point_noise_model
            if iteration >= axial_start_iteration
            else "isotropic",
            axial_floor_fraction=axial_floor_fraction,
            axial_range_power=axial_range_power,
        )
        objective.initialize_whitening(x)
        residual = objective.fun if jacobian_mode == "analytic" else objective.residual_only
        initial_residual = residual(x)
        fit = least_squares(
            residual,
            x,
            jac=objective.jac if jacobian_mode == "analytic" else "3-point",
            loss=loss,
            f_scale=robust_scale,
            x_scale="jac",
            max_nfev=max_nfev,
            bounds=(-bounds, bounds),
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-8,
        )
        all_success &= bool(fit.success)
        change = np.linalg.norm(fit.x - x)
        effective_tolerance = tolerance
        if uncertainty_step_fraction:
            local_r = objective.fun(fit.x)
            local_weights = _sqrt_robust_weights(local_r, loss, robust_scale)
            local_diagnostics = analyze(objective.jac(fit.x) * local_weights[:, None])
            # Do not let infinite gauge uncertainty make arbitrary steps pass.
            if local_diagnostics.rank == len(x):
                effective_tolerance = np.maximum(
                    tolerance, uncertainty_step_fraction * np.array(local_diagnostics.sigma)
                )
        scaled_step = float(np.max(np.abs(fit.x - x) / effective_tolerance))
        damping = step_relaxation if scaled_step <= relaxation_step_ratio else 1.0
        x = fit.x if damping == 1.0 else x + damping * (fit.x - x)
        fitted_residual = objective.residual_only(x)
        history.append(
            {
                "iteration": iteration + 1,
                "matches": len(fitted_residual),
                "initial_rms_mm": float(np.sqrt(np.mean(initial_residual**2)) * sigma * 1000),
                "fitted_rms_mm": float(np.sqrt(np.mean(fitted_residual**2)) * sigma * 1000),
                "cost": float(fit.cost),
                "parameter_step_norm": float(change),
                "step_relaxation": damping,
                "accepted_step_norm": float(change * damping),
                "tolerance_step_ratio": scaled_step,
                "uncertainty_step_fraction": uncertainty_step_fraction,
                "point_noise_model": objective.point_noise_model,
                "nfev": fit.nfev,
                "solver_success": bool(fit.success),
                "solver_status": int(fit.status),
                "solver_message": str(fit.message),
                "correspondence_distance_m": float(schedule[schedule_level]),
                "distance_schedule_level": schedule_level,
                "trim_fraction": trim_fraction if iteration >= trim_start_iteration else 0.0,
            }
        )
        final_noise_active = objective.point_noise_model == point_noise_model
        stable_iterations = (
            stable_iterations + 1
            if scaled_step <= 1.0 and final_noise_active and fit.success
            else 0
        )
        if stable_iterations >= convergence_patience:
            if distance_schedule_trigger == "stable" and active_level < len(schedule) - 1:
                active_level += 1
                stable_iterations = 0
                continue
            converged = True
            break
    # Diagnostics describe the last, refreshed, fixed correspondence set.
    matches = correspondences(x, iteration, schedule_level)
    caches.clear()
    objective = _UpperObjective(
        robot,
        matches,
        chest_nominal,
        kinematics=kinematics,
        sigma=sigma,
        estimate_camera=estimate_camera,
        encoder_sigma_rad=encoder_sigma_rad,
        estimate_depth_scale=estimate_depth_scale,
        point_noise_model=point_noise_model,
        axial_floor_fraction=axial_floor_fraction,
        axial_range_power=axial_range_power,
    )
    objective.initialize_whitening(x)
    r = objective.fun(x)
    raw_r = objective.raw_residual(x)
    # Huber Gauss-Newton weights; conditional on fixed ICP associations.
    weights = _sqrt_robust_weights(r, loss, robust_scale)
    diagnostics = analyze(
        objective.jac(x) * weights[:, None], max_sigma=max_sigma, parameter_scale=parameter_scale
    )
    frame_matches = [sum(len(g.observed) for g in groups) for _, groups in matches]
    link_matches = {}
    for _, groups in matches:
        for group in groups:
            link_matches[group.link] = link_matches.get(group.link, 0) + len(group.observed)
    normalized_rms = float(np.sqrt(np.mean(r**2)))
    rejection_fraction = 1 - len(r) / sum(len(f.points_camera) for f in frames)
    coverage_passed = rejection_fraction <= max_rejection_fraction
    result = UpperResult(
        offsets=x[:n],
        chest_transform=chest_nominal @ se3_exp(correction(x)),
        correction=correction(x),
        diagnostics=diagnostics,
        rms_m=float(np.sqrt(np.mean(raw_r**2)) * sigma),
        correspondences=len(r),
        success=bool(fit.success),
        iterations=iteration + 1,
        history=history,
        converged=converged,
        rejection_fraction=rejection_fraction,
        at_bounds=bool(np.any(np.abs(x) >= bounds * (1 - 1e-6))),
        frame_matches=frame_matches,
        link_matches=link_matches,
        initialization=initialization,
        quality_passed=normalized_rms <= max_normalized_rms and coverage_passed,
        quality={
            "normalized_rms": normalized_rms,
            "limit": max_normalized_rms,
            "basis": f"{point_noise_model} point/plane noise plus optional shared encoder covariance",
            "point_noise_model": point_noise_model,
            "coverage_passed": coverage_passed,
            "rejection_fraction": rejection_fraction,
            "max_rejection_fraction": max_rejection_fraction,
        },
        estimate_camera=estimate_camera,
        estimate_depth_scale=estimate_depth_scale,
        depth_scale=layout.depth_scale(x),
        residual_profile=residual_profile(matches, raw_r * sigma),
        all_inner_success=all_success,
    )
    if (
        local_continuation
        and not converged
        and result.success
        and result.quality_passed
        and not result.at_bounds
        and diagnostics.rank == len(x)
        and all(diagnostics.supported)
    ):
        # Continue a noise-consistent local fit before changing its camera basin.
        # The complete proposed step still controls convergence in the child.
        continued = _continue_local_fit(result, x, restart_arguments)
        if continued is not None:
            return continued
    if (
        allow_restarts
        and estimate_camera
        and diagnostics.rank == len(x)
        and (not converged or not result.quality_passed)
    ):
        # Rigid CAD geometry can have repeated features (e.g. a long body tube).
        # Retry bounded neighboring camera translations, selecting by measured
        # residual consistency only; no injected offsets or truth enter here.
        return _retry_camera_fit(result, x, bounds, chest_nominal, restart_arguments)
    return result


def calibrate_wrist(
    body_motions,
    camera_motions,
    nominal=None,
    translation_sigma=0.001,
    rotation_sigma=DEFAULT_ROTATION_SIGMA,
):
    """Generic AX=XB wrist kernel, NOT the unspecified mutual-view frontend.

    Call after freezing arm/chest estimates. Motions must already be formed in
    the corrected wrist-link frame. Rich excitation is needed for full SE(3).
    """
    a, b = np.asarray(body_motions), np.asarray(camera_motions)
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (4, 4) or len(a) < 2:
        raise ValueError("Expected matching (N,4,4) motion arrays")
    if translation_sigma <= 0 or rotation_sigma <= 0:
        raise ValueError("Noise standard deviations must be positive")
    nominal = np.eye(4) if nominal is None else np.asarray(nominal)
    sigma = np.r_[np.full(3, translation_sigma), np.full(3, rotation_sigma)]

    def residual(x):
        transform = nominal @ se3_exp(x)
        errors = np.empty((len(a), 6))
        # A trajectory may supply all motion pairs. Bound temporary pose
        # stacks while preserving the AX=XB residual and its row order.
        for start in range(0, len(a), 4096):
            rows = slice(start, start + 4096)
            delta = _inverse_batch(a[rows] @ transform) @ transform @ b[rows]
            errors[rows] = _se3_log_batch(delta) / sigma
        return errors.ravel()

    fit = least_squares(residual, np.zeros(6), jac="3-point")
    return nominal @ se3_exp(fit.x), analyze(jacobian(residual, fit.x)), bool(fit.success)
