"""Joint-limit-constrained nominal IK for synthetic reaching excitations.

No collision, dynamics, velocity or hardware execution is implied by an IK
solution. This planner only creates numerical calibration test configurations.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .geometry import _se3_log_batch, inverse, se3_log, so3_exp, validate_transform
from .kinematics import _batch_fk

# Bound the workspace occupied by simultaneous 4x4 link transforms.
_MAX_BATCH_TRANSFORMS = 32768


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    position_errors_m: dict
    rotation_errors_rad: dict


def _three_point_jacobian(residuals, q, lower, upper):
    """Batch the bounded three-point differences used by least_squares."""
    step = np.finfo(float).eps ** (1 / 3) * np.maximum(1.0, np.abs(q))
    below, above = q - lower, upper - q
    near, far = np.minimum(below, above), np.maximum(below, above)
    # Close to a limit, take two steps towards the roomier side. In a
    # narrow interval a shorter centered stencil can still fit both sides.
    sided = (near < step) & (near < 0.5 * far)
    forward = np.minimum(step, 0.5 * far)
    h = np.where(sided, np.where(above >= below, forward, -forward), np.minimum(step, near))

    n = len(q)
    i = np.arange(n)
    samples = np.broadcast_to(q, (2 * n + int(sided.any()), n)).copy()
    samples[i, i] += np.where(sided, h, -h)
    samples[n + i, i] += np.where(sided, 2 * h, h)
    # Use the actual floating-point endpoints, including at a joint limit.
    dx = samples[n + i, i] - np.where(sided, q, samples[i, i])
    values = residuals(samples)
    first, second = values[:n], values[n : 2 * n]
    change = second - first
    if sided.any():
        change[sided] = -3 * values[-1] + 4 * first[sided] - second[sided]
    return (change / dx[:, None]).T


def solve_ik(
    robot,
    targets,
    initial=None,
    *,
    regularization=1e-4,
    max_nfev=200,
    position_tolerance=0.001,
    rotation_tolerance=0.01,
):
    if not targets:
        raise ValueError("IK requires at least one target")
    targets = {link: validate_transform(t, f"IK target {link}") for link, t in targets.items()}
    joints = {j.name: j for j in robot.joints}
    lower = np.array([max(-np.pi, joints[name].lower) for name in robot.active_names])
    upper = np.array([min(np.pi, joints[name].upper) for name in robot.active_names])
    q0 = np.zeros(len(lower)) if initial is None else np.asarray(initial, dtype=float)
    q0 = np.clip(q0, lower + 1e-8, upper - 1e-8)

    inverses = np.stack([inverse(t) for t in targets.values()])
    batch_size = 2 * len(lower) + 1
    forward = None
    if batch_size * (len(joints) + 1) <= _MAX_BATCH_TRANSFORMS:
        forward = _batch_fk(robot, targets)

    def residuals(states):
        transforms = forward(states)
        errors = inverses @ np.stack([transforms[link] for link in targets], axis=1)
        twists = _se3_log_batch(errors.reshape(-1, 4, 4)).reshape(len(states), -1)
        return np.concatenate((twists, regularization * (states - q0)), axis=1)

    def residual(q):
        if forward is not None:
            return residuals(q[None, :])[0]
        transforms = robot.fk(q)
        errors = [se3_log(t @ transforms[link]) for t, link in zip(inverses, targets, strict=True)]
        return np.concatenate((*errors, regularization * (q - q0)))

    def jacobian(q):
        return _three_point_jacobian(residuals, q, lower, upper)

    fit = least_squares(
        residual,
        q0,
        jac=jacobian if forward is not None else "3-point",
        bounds=(lower, upper),
        max_nfev=max_nfev,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    transforms = robot.fk(fit.x)
    errors = {link: se3_log(inverse(t) @ transforms[link]) for link, t in targets.items()}
    positions = {link: float(np.linalg.norm(v[:3])) for link, v in errors.items()}
    rotations = {link: float(np.linalg.norm(v[3:])) for link, v in errors.items()}
    success = (
        fit.success
        and max(positions.values()) <= position_tolerance
        and max(rotations.values()) <= rotation_tolerance
    )
    return IKResult(fit.x, bool(success), positions, rotations)


def sample_reaching_poses(
    robot, nominal_targets, count, *, seed=0, position_jitter_m=0.025, rotation_jitter_rad=0.12
):
    rng = np.random.default_rng(seed)
    previous = None
    poses = []
    attempts = 0
    while len(poses) < count and attempts < count * 8:
        attempts += 1
        targets = {}
        for link, nominal in nominal_targets.items():
            target = np.asarray(nominal).copy()
            target[:3, 3] += rng.normal(0, position_jitter_m, 3)
            target[:3, :3] = so3_exp(rng.normal(0, rotation_jitter_rad, 3)) @ target[:3, :3]
            targets[link] = target
        fit = solve_ik(robot, targets, previous)
        if fit.success:
            poses.append(fit.q)
            previous = fit.q
    if len(poses) != count:
        raise RuntimeError(f"Only {len(poses)}/{count} reaching targets were reachable")
    return np.asarray(poses)
