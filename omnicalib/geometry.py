"""T_AB maps coordinates in B to A; twists are [translation, rotation], SI units."""

import numpy as np
from scipy.spatial.transform import Rotation


def skew(v):
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def validate_transform(transform, name="transform", tolerance=1e-6):
    transform = np.asarray(transform, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    r = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1], atol=tolerance, rtol=0)
        or not np.allclose(r.T @ r, np.eye(3), atol=tolerance, rtol=0)
        or not np.isclose(np.linalg.det(r), 1.0, atol=tolerance, rtol=0)
    ):
        raise ValueError(f"{name} must be a proper rigid transform in SE(3)")
    return transform


def so3_exp(phi):
    return Rotation.from_rotvec(phi).as_matrix()


def so3_log(rotation):
    return Rotation.from_matrix(rotation).as_rotvec()


def pose(rotation=None, translation=None):
    result = np.eye(4)
    if rotation is not None:
        result[:3, :3] = rotation
    if translation is not None:
        result[:3, 3] = translation
    return result


def inverse(transform):
    r = transform[:3, :3].T
    return pose(r, -r @ transform[:3, 3])


def _inverse_batch(transforms):
    """Apply inverse to a stack of rigid transforms."""
    # A noncontiguous stack can change the dot product order relative to
    # negating each individual rotation before multiplying its translation.
    if not transforms.flags.c_contiguous:
        return np.array([inverse(t) for t in transforms])
    rotation = transforms[:, :3, :3].swapaxes(1, 2)
    result = np.empty((len(transforms), 4, 4))
    result[:, :3, :3] = rotation
    result[:, :3, 3:4] = -rotation @ transforms[:, :3, 3:4]
    result[:, 3] = [0, 0, 0, 1]
    return result


def _left_jacobian(phi):
    angle = np.linalg.norm(phi)
    k = skew(phi)
    if angle < 1e-5:
        a = 0.5 - angle**2 / 24 + angle**4 / 720
        b = 1 / 6 - angle**2 / 120 + angle**4 / 5040
    else:
        a = (1 - np.cos(angle)) / angle**2
        b = (angle - np.sin(angle)) / angle**3
    return np.eye(3) + a * k + b * k @ k


def _left_jacobian_batch(phi):
    x, y, z = phi.T
    k = np.zeros((len(phi), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -z, y, -x
    k[:, 1, 0], k[:, 2, 0], k[:, 2, 1] = z, -y, x

    # Match the scalar norm's dot product and scalar powers in _left_jacobian.
    # An axis reduction or array ** can change a finite difference by several ulps.
    angle = np.sqrt((phi[:, None, :] @ phi[:, :, None])[:, 0, 0])
    small = angle < 1e-5
    a, b = np.empty_like(angle), np.empty_like(angle)
    if small.any():
        t = angle[small]
        t2, t4 = np.float_power(t, 2), np.float_power(t, 4)
        a[small] = 0.5 - t2 / 24 + t4 / 720
        b[small] = 1 / 6 - t2 / 120 + t4 / 5040
    t = angle[~small]
    a[~small] = (1 - np.cos(t)) / np.float_power(t, 2)
    b[~small] = (t - np.sin(t)) / np.float_power(t, 3)
    return np.eye(3) + a[:, None, None] * k + (b[:, None, None] * k) @ k


def se3_exp(xi):
    xi = np.asarray(xi, dtype=float)
    return pose(so3_exp(xi[3:]), _left_jacobian(xi[3:]) @ xi[:3])


def se3_pose_derivatives(nominal, xi):
    """Central differences of the first three rows of nominal @ se3_exp(xi).

    Evaluate both endpoints of all six coordinates together. Preserve
    subtraction before multiplication by the nominal transform.
    """
    xi = np.asarray(xi, dtype=float)
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(xi))
    delta = np.diag(steps)
    endpoints = np.concatenate((xi + delta, xi - delta))
    # The common bottom row cancels in every difference.
    poses = np.zeros((12, 4, 4))
    angles = endpoints[:, 3:]
    poses[:, :3, :3] = so3_exp(angles)
    poses[:, :3, 3:4] = _left_jacobian_batch(angles) @ endpoints[:, :3, None]
    difference = nominal @ (poses[:6] - poses[6:])
    return difference[:, :3, :] / (2 * steps[:, None, None])


def se3_log(transform):
    phi = so3_log(transform[:3, :3])
    return np.r_[np.linalg.solve(_left_jacobian(phi), transform[:3, 3]), phi]


def _se3_log_batch(transforms):
    """Evaluate se3_log on a stack of poses, preserving scalar rounding."""
    phi = so3_log(transforms[:, :3, :3])
    left = _left_jacobian_batch(phi)
    # An explicit column works with both NumPy 1 and 2 batched solves.
    translation = np.linalg.solve(left, transforms[:, :3, 3:4])[:, :, 0]
    return np.concatenate((translation, phi), axis=1)


def transform_points(transform, points):
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


def mean_se3(transforms, tolerance=1e-11, max_iterations=50):
    """Right-invariant log mean, for tightly clustered inter-foot transforms."""
    transforms = np.asarray(transforms)
    if len(transforms) == 0:
        raise ValueError("At least one pose is required")
    mean = transforms[0].copy()
    for _ in range(max_iterations):
        increment = np.mean(_se3_log_batch(inverse(mean) @ transforms), axis=0)
        mean = mean @ se3_exp(increment)
        if np.linalg.norm(increment) < tolerance:
            return mean
    raise RuntimeError("SE(3) mean did not converge; check frame consistency")


def rotation_error_deg(estimate, reference):
    return float(np.rad2deg(np.linalg.norm(so3_log(reference.T @ estimate))))
