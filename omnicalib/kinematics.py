"""URDF FK with fixed, revolute, continuous, prismatic and mimic joints."""

import xml.etree.ElementTree as ET
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import pose, so3_exp

# Bound the workspace occupied by simultaneous 4x4 link transforms.
_MAX_BATCH_TRANSFORMS = 32768


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    kind: str = "revolute"
    lower: float = -np.inf
    upper: float = np.inf
    mimic: str | None = None
    multiplier: float = 1.0
    offset: float = 0.0


def _rotation_screw(axis, origin):
    """Spatial twist [origin cross axis, axis] for one pose or columns of poses."""
    x, y, z = origin
    wx, wy, wz = axis
    return np.array([y * wz - z * wy, z * wx - x * wz, x * wy - y * wx, wx, wy, wz])


class Robot:
    def __init__(self, root, joints):
        self.root = root
        self.joints = list(joints)
        self._by_name = {j.name: j for j in self.joints}
        if len(self._by_name) != len(self.joints):
            raise ValueError("Joint names must be unique")
        self.active_names = [j.name for j in self.joints if j.kind != "fixed" and j.mimic is None]
        children = [j.child for j in self.joints]
        if len(set(children)) != len(children) or root in children:
            raise ValueError("Each non-root link must have one parent")
        for j in self.joints:
            if j.kind not in ("fixed", "revolute", "continuous", "prismatic"):
                raise ValueError(f"Unsupported joint type: {j.kind}")
            if np.shape(j.origin) != (4, 4) or not np.isfinite(j.origin).all():
                raise ValueError("Joint origins must be finite 4x4 transforms")
            if j.kind != "fixed" and (
                np.shape(j.axis) != (3,)
                or not np.isfinite(j.axis).all()
                or not np.isclose(np.linalg.norm(j.axis), 1.0)
            ):
                raise ValueError("Active joint axes must be finite unit vectors")
        known, pending = {root}, self.joints.copy()
        self._ordered = []
        while pending:
            ready = [j for j in pending if j.parent in known]
            if not ready:
                raise ValueError("Disconnected or cyclic kinematic tree")
            self._ordered.extend(ready)
            known.update(j.child for j in ready)
            ready_names = {j.name for j in ready}
            pending = [j for j in pending if j.name not in ready_names]
        # A URDF joint follows at most one independent coordinate, even
        # through a chain of mimic joints. Resolve its affine map once.
        self._drivers = {}
        indices = {name: i for i, name in enumerate(self.active_names)}

        def resolve(name, visited=()):
            if name in self._drivers:
                return self._drivers[name]
            if name in visited or name not in self._by_name:
                raise ValueError("Invalid or cyclic mimic dependency")
            j = self._by_name[name]
            if j.kind == "fixed":
                driver = (None, 0.0, 0.0)
            elif j.mimic is None:
                driver = (indices[name], 1.0, 0.0)
            else:
                source, gain, bias = resolve(j.mimic, visited + (name,))
                driver = (source, j.multiplier * gain, j.multiplier * bias + j.offset)
            self._drivers[name] = driver
            return driver

        for j in self.joints:
            resolve(j.name)

    def _positions(self, q, names=None):
        if isinstance(q, dict):
            try:
                positions = np.array([q[name] for name in self.active_names], dtype=float)
            except KeyError as error:
                raise ValueError(f"Missing independent joint state: {error.args[0]}") from error
        elif names is not None:
            if len(q) != len(names) or len(set(names)) != len(names):
                raise ValueError("Joint vector length/name mismatch")
            return self._positions(dict(zip(names, q, strict=True)))
        else:
            positions = np.asarray(q, dtype=float)
        if positions.shape != (len(self.active_names),) or not np.isfinite(positions).all():
            raise ValueError("Expected one finite value for each independent joint")
        return positions

    def _for_links(self, links):
        """Limit FK to these links and their ancestors, keeping the full joint state."""
        required = set(links)
        ordered = []
        for joint in reversed(self._ordered):
            if joint.child in required:
                ordered.append(joint)
                required.add(joint.parent)
        # Keep the resolved drivers, including mimic sources on branches
        # whose own poses are unused. The original model remains available.
        view = copy(self)
        view._ordered = ordered[::-1]
        return view

    def _forward(self, q, with_jacobians=False, columns=None):
        transforms = {self.root: np.eye(4)}
        if with_jacobians:
            # Match the column-major layout of selecting columns from the
            # full matrix. BLAS rounding can otherwise change the ICP path.
            width = len(self.active_names) if columns is None else len(columns)
            order = "C" if columns is None else "F"
            screws = {self.root: np.zeros((6, width), order=order)}
        for joint in self._ordered:
            before = transforms[joint.parent] @ joint.origin
            if joint.kind == "fixed":
                transforms[joint.child] = before
                if with_jacobians:
                    screws[joint.child] = screws[joint.parent].copy(order="K")
                continue
            motion = np.eye(4)
            source, gain, bias = self._drivers[joint.name]
            value = gain * q[source] + bias if source is not None else bias
            if joint.kind in ("revolute", "continuous"):
                motion[:3, :3] = so3_exp(joint.axis * value)
            elif joint.kind == "prismatic":
                motion[:3, 3] = joint.axis * value
            transforms[joint.child] = before @ motion
            if with_jacobians:
                jac = screws[joint.parent].copy(order="K")
                screws[joint.child] = jac
                index = source if columns is None else columns.get(source)
                if index is None or gain == 0.0:
                    continue
                axis = before[:3, :3] @ joint.axis
                if joint.kind in ("revolute", "continuous"):
                    screw = _rotation_screw(axis, before[:3, 3])
                    jac[:, index] += screw if gain == 1.0 else gain * screw
                elif joint.kind == "prismatic":
                    jac[:3, index] += axis if gain == 1.0 else gain * axis
        return (transforms, screws) if with_jacobians else transforms

    def fk(self, q, names=None):
        return self._forward(self._positions(q, names))

    def fk_with_jacobian(self, q):
        """Return FK and spatial screws [v,w] in root coordinates per link.

        Each column gives dp/dq = v + w cross p for ANY root-coordinate point
        rigidly attached to that link. Mimic multipliers propagate by chain rule.
        """
        return self._forward(self._positions(q), with_jacobians=True)

    def calibration_independent_links(self, names=None):
        names = self.active_names if names is None else names
        columns = {self.active_names.index(name) for name in names}
        moving = {self.root: False}
        for joint in self._ordered:
            source, gain, _ = self._drivers[joint.name]
            moving[joint.child] = moving[joint.parent] or (source in columns and gain != 0)
        return {link for link, depends in moving.items() if not depends}

    def select(self, names, fixed_positions=None):
        return SelectedRobot(self, names, fixed_positions)

    @classmethod
    def from_urdf(cls, path):
        root = ET.parse(Path(path)).getroot()
        joints = []
        links = {e.attrib["name"] for e in root.findall("link")}
        children = set()
        for e in root.findall("joint"):
            mimic = e.find("mimic")
            origin = e.find("origin")
            xyz = (
                np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                if origin is not None
                else np.zeros(3)
            )
            rpy = (
                np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                if origin is not None
                else np.zeros(3)
            )
            axis_element = e.find("axis")
            axis = (
                np.fromstring(axis_element.get("xyz", "1 0 0"), sep=" ")
                if axis_element is not None
                else np.array([1.0, 0, 0])
            )
            if np.linalg.norm(axis) == 0 and e.get("type") != "fixed":
                raise ValueError("Joint axis must be nonzero")
            if e.get("type") == "fixed":
                axis = np.array([1.0, 0, 0])
            parent, child = e.find("parent").get("link"), e.find("child").get("link")
            if parent not in links or child not in links or child in children:
                raise ValueError("Invalid parent/child links in URDF")
            children.add(child)
            limit = e.find("limit")
            joints.append(
                Joint(
                    e.get("name"),
                    parent,
                    child,
                    pose(Rotation.from_euler("xyz", rpy).as_matrix(), xyz),
                    axis / np.linalg.norm(axis),
                    e.get("type"),
                    float(limit.get("lower", "-inf")) if limit is not None else -np.inf,
                    float(limit.get("upper", "inf")) if limit is not None else np.inf,
                    mimic.get("joint") if mimic is not None else None,
                    float(mimic.get("multiplier", "1")) if mimic is not None else 1.0,
                    float(mimic.get("offset", "0")) if mimic is not None else 0.0,
                )
            )
        roots = links - children
        if len(roots) != 1:
            raise ValueError("URDF must have exactly one root link")
        model = cls(roots.pop(), joints)
        model.fk(np.zeros(len(model.active_names)))
        return model


class SelectedRobot:
    """Calibrate any joint subset; other joints are fixed at explicitly given states.

    Defaults are zero. For real data, freeze only stationary joints; per-frame
    uncalibrated joint motion needs a separate full-state adapter.
    """

    def __init__(self, robot, names, fixed_positions=None):
        self.robot = robot
        self.root, self.joints = robot.root, robot.joints
        self.active_names = list(names)
        if not names or len(set(names)) != len(names) or not set(names) <= set(robot.active_names):
            raise ValueError("Select unique independent joint names from the URDF")
        self._columns = {robot.active_names.index(name): i for i, name in enumerate(names)}
        self.fixed_positions = dict.fromkeys(robot.active_names, 0.0)
        if fixed_positions:
            if not set(fixed_positions) <= set(robot.active_names):
                raise ValueError("Unknown fixed joint")
            self.fixed_positions.update(fixed_positions)

    def _full_positions(self, q, fixed_positions):
        if len(q) != len(self.active_names):
            raise ValueError("Selected joint vector length mismatch")
        state = self.fixed_positions.copy()
        if fixed_positions:
            if not set(fixed_positions) <= set(self.robot.active_names) - set(self.active_names):
                raise ValueError(
                    "Per-frame fixed positions must name only uncalibrated independent joints"
                )
            state.update(fixed_positions)
        state.update(zip(self.active_names, q, strict=True))
        return state

    def _for_links(self, links):
        return self.robot._for_links(links).select(self.active_names, self.fixed_positions)

    def fk(self, q, fixed_positions=None):
        return self.robot.fk(self._full_positions(q, fixed_positions))

    def fk_with_jacobian(self, q, fixed_positions=None):
        full = self.robot._positions(self._full_positions(q, fixed_positions))
        return self.robot._forward(full, with_jacobians=True, columns=self._columns)

    def calibration_independent_links(self):
        return self.robot.calibration_independent_links(self.active_names)


def _batch_fk(robot, links=None, *, fixed_positions=None):
    """Prepare repeated FK on built-in double precision trees only."""
    model = robot.robot if type(robot) is SelectedRobot else robot
    if type(model) is not Robot or not robot.active_names:
        return None
    # In NumPy 1.x a float32 axis multiplied by a scalar can stay float32.
    # Keep scalar FK for custom models and nonstandard coordinate types.
    if any(
        np.asarray(j.axis).dtype.kind not in "iu" and np.asarray(j.axis).dtype != float
        for j in model._ordered
        if j.kind != "fixed"
    ):
        return None
    return _BatchFK(robot if links is None else robot._for_links(links), fixed_positions)


class _BatchFK:
    """Compute all joint motions in one batch, then follow the tree in FK order."""

    def __init__(self, robot, fixed_positions):
        self.width = len(robot.active_names)
        self.columns = None
        selected = None
        if type(robot) is SelectedRobot:
            selected = robot._columns
            self.columns = np.fromiter(selected, dtype=int)
            zeros = np.zeros(self.width)
            self.fixed = np.column_stack(
                [
                    robot.robot._positions(robot._full_positions(zeros, fixed))
                    for fixed in fixed_positions or [None]
                ]
            )
            robot = robot.robot
        elif fixed_positions:
            raise ValueError("Per-frame uncalibrated states require a selected-joint model")
        self.root = robot.root
        moving = [j for j in robot._ordered if j.kind != "fixed"]
        moving.sort(key=lambda j: j.kind == "prismatic")
        self.rotations = sum(j.kind != "prismatic" for j in moving)
        self.axes = np.array([j.axis for j in moving], dtype=float)
        drivers = [robot._drivers[j.name] for j in moving]
        # A mimic of a fixed joint has no source and a zero gain.
        self.indices = np.array([0 if i is None else i for i, _, _ in drivers], dtype=int)
        self.gains = np.array([g for _, g, _ in drivers])[:, None]
        self.biases = np.array([b for _, _, b in drivers])[:, None]
        slots = {j.name: i for i, j in enumerate(moving)}
        self.steps = []
        for joint in robot._ordered:
            source, gain, _ = robot._drivers[joint.name]
            column = source if selected is None else selected.get(source)
            self.steps.append((joint, slots.get(joint.name), column, gain))

    def __call__(self, q, *, with_jacobians=False):
        if q.shape != (len(q), self.width) or not np.isfinite(q).all():
            raise ValueError("Expected a finite joint vector for each pose")
        count = len(q)
        positions = q.T
        if self.columns is not None:
            positions = np.empty((len(self.fixed), count))
            positions[:] = self.fixed
            positions[self.columns] = q.T
        poses = {self.root: np.broadcast_to(np.eye(4), (count, 4, 4))}
        moving = len(self.indices)
        if moving:
            values = self.gains * positions[self.indices] + self.biases
            delta = self.axes[:, None, :] * values[:, :, None]
            motions = np.zeros((moving, count, 4, 4))
            motions[:, :, 3, 3] = 1.0
            n = self.rotations
            if n:
                rotations = so3_exp(delta[:n].reshape(-1, 3))
                motions[:n, :, :3, :3] = rotations.reshape(n, count, 3, 3)
            if n < moving:
                motions[n:, :, :3, :3] = np.eye(3)
                motions[n:, :, :3, 3] = delta[n:]
        if with_jacobians:
            # Match the per-frame memory order of Robot._forward. The BLAS
            # results of multiplying these matrices feed the ICP stop tests.
            root = (
                np.zeros((count, 6, self.width))
                if self.columns is None
                else np.zeros((count, self.width, 6)).transpose(0, 2, 1)
            )
            screws = {self.root: root}
        for joint, slot, column, gain in self.steps:
            before = poses[joint.parent] @ joint.origin
            poses[joint.child] = before if slot is None else before @ motions[slot]
            if with_jacobians:
                parent = screws[joint.parent]
                if column is None or gain == 0.0:
                    screws[joint.child] = parent
                    continue
                jac = parent.copy(order="K")
                axis = before[:, :3, :3] @ joint.axis
                if joint.kind == "prismatic":
                    jac[:, :3, column] += axis if gain == 1.0 else gain * axis
                else:
                    screw = _rotation_screw(axis.T, before[:, :3, 3].T).T
                    jac[:, :, column] += screw if gain == 1.0 else gain * screw
                screws[joint.child] = jac
        return (poses, screws) if with_jacobians else poses
