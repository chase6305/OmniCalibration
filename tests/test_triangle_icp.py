from dataclasses import asdict

import numpy as np
import pytest

from omnicalib import upper
from omnicalib.geometry import inverse, pose, se3_exp, transform_points
from omnicalib.kinematics import Joint, Robot
from omnicalib.synthetic import _box
from omnicalib.upper import DepthFrame, Surface, _match_frame, calibrate_upper


def _parallel_plates():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    joint = Joint("slide", "base", "arm", pose(), np.array([0.0, 0.0, 1.0]), "prismatic")
    mesh = trimesh.Trimesh(
        vertices=[[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    return Robot("base", [joint]), [
        Surface(link, [[0, 0, 0]], [[0, 0, 1]], mesh) for link in ("base", "arm")
    ]


def _assert_same_matches(actual, expected):
    assert [group.link for group in actual] == [group.link for group in expected]
    for got, want in zip(actual, expected, strict=True):
        for field in ("rows", "local_points", "local_normals", "observed"):
            np.testing.assert_array_equal(getattr(got, field), getattr(want, field))


def test_previous_points_shrink_search_but_do_not_fix_the_winning_link(monkeypatch):
    robot, surfaces = _parallel_plates()
    frame = DepthFrame([0.25], [[0, 0, 0.1875], [0, 0, -0.25], [0, 0, 0.625]])

    def match(offset, previous=()):
        return _match_frame(
            robot, surfaces, frame, [offset], np.eye(4), 0.25, "triangle", 0, previous=previous
        )

    first = match(0.0)
    assert [group.link for group in first] == ["arm"]
    np.testing.assert_array_equal(first[0].rows, [0])
    limits = []
    index = surfaces[1]._triangle_index
    improvements = index.improvements

    def record(points, best, radii, **kwargs):
        limits.append(radii.copy())
        return improvements(points, best, radii, **kwargs)

    monkeypatch.setattr(index, "improvements", record)
    _assert_same_matches(match(0.0, first), first)
    assert len(limits) == 1 and 0.0625 <= limits[0][0] < 0.25
    np.testing.assert_array_equal(limits[0][1:], [0.25, 0.25])

    # The two plates are now equidistant from row 0. Original surface order
    # wins. Rows exactly at the gate stay out, even if they were unmatched.
    tied = match(0.125, first)
    _assert_same_matches(tied, match(0.125))
    assert [group.link for group in tied] == ["base"]
    np.testing.assert_array_equal(tied[0].rows, [0])
    # A previously rejected row can enter on the next pose.
    moved = match(0.25, tied)
    _assert_same_matches(moved, match(0.25))
    np.testing.assert_array_equal(moved[1].rows, [2])


def test_overly_tight_previous_bound_retries_at_the_original_gate():
    robot, surfaces = _parallel_plates()
    frame = DepthFrame([0.25], [[0, 0, 0.0625], [0, 0, 0.125], [0, 0, 1]])
    args = (robot, surfaces, frame, [0.0], np.eye(4), 0.2, "triangle", 0)
    previous = _match_frame(*args)
    # Simulate a projected witness that is numerically off the surface.
    previous[0].local_points[0] = frame.points_camera[0]
    _assert_same_matches(_match_frame(*args, previous=previous), _match_frame(*args))


@pytest.mark.parametrize("rows", [[1], [0, 2]])
def test_retry_projects_only_unresolved_rows_in_the_original_coordinates(monkeypatch, rows):
    robot, surfaces = _parallel_plates()
    transform = se3_exp([0.5, -0.2, 0.8, -0.44, 0.28, 0.86])
    mount = Joint("mount", "root", "base", transform, np.array([0, 0, 1]), "fixed")
    robot = Robot("root", [mount, *robot.joints])
    frame = DepthFrame([0.25], [[0.38, 0.1, 0.06], [0.39, -0.85, 0.04], [-0.42, 0.5, 0.07]])
    args = (robot, surfaces, frame, [0.0], transform, 0.2, "triangle", 0)
    expected = _match_frame(*args)
    previous = _match_frame(*args)
    previous[0].local_points[rows] = frame.points_camera[rows]

    queries = []
    index = surfaces[0]._triangle_index
    improvements = index.improvements

    def record(points, *args, **kwargs):
        queries.append(points.copy())
        return improvements(points, *args, **kwargs)

    monkeypatch.setattr(index, "improvements", record)
    _assert_same_matches(_match_frame(*args, previous=previous), expected)
    first, retry = queries
    np.testing.assert_array_equal(retry, first[rows])


def test_anchor_search_keeps_competing_links_and_skips_unreachable_rows():
    robot, surfaces = _parallel_plates()
    frame = DepthFrame([0.25], [[0, 0, 0.0625], [0, 0, 0.1875], [0, 0, 0.3125]])
    args = (robot, surfaces, frame, [0.0], np.eye(4), 0.2, "triangle", 0)
    full = _match_frame(*args)
    restricted = _match_frame(*args, anchor_links={"base"})
    _assert_same_matches(restricted[:1], full[:1])
    np.testing.assert_array_equal(restricted[0].rows, [0])
    # Row 1 is close enough to the base but the arm wins. Row 2 cannot
    # reach the base at all and returns when full fitting starts.
    np.testing.assert_array_equal(restricted[1].rows, [1])
    np.testing.assert_array_equal(full[1].rows, [1, 2])
    _assert_same_matches(_match_frame(*args, previous=restricted), full)


@pytest.mark.parametrize("scope", ["link", "frame"])
@pytest.mark.parametrize("distance_normals", [True, False])
def test_motion_scale_and_trimming_match_full_search(scope, distance_normals):
    robot, surfaces = _parallel_plates()
    rng = np.random.default_rng(740)
    frame = DepthFrame([0.25], rng.uniform([-1.2, -1.2, -0.1], [1.2, 1.2, 0.4], (180, 3)))
    previous = ()
    for shift, scale, gate, trim in [
        (0.0, 1.0, 0.2, 0.15),
        (0.01, 1.01, 0.15, 0.0),
        (0.02, 0.99, 0.08, 0.35),
        (-0.1, 1.0, 0.03, 0.1),
    ]:
        camera = pose(translation=[0.1, 0, -shift])
        args = (
            robot,
            surfaces,
            frame,
            [shift],
            camera,
            gate,
            "triangle",
            trim,
            distance_normals,
            scope,
            scale,
        )
        previous = _match_frame(*args, previous=previous)
        _assert_same_matches(previous, _match_frame(*args))


def test_joint_camera_and_scale_fit_matches_fresh_full_search(monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    rng = np.random.default_rng(528)
    robot = Robot("base", [Joint("joint", "base", "arm", pose(), np.array([0, 0, 1.0]))])
    surfaces = []
    for link, x in [("base", -0.2), ("arm", 0.2)]:
        center = np.array([x, 0, 0])
        size = np.array([0.15, 0.12, 0.1])
        surface = _box(rng, link, center, size, per_face=16)
        surface.mesh = trimesh.creation.box(extents=size).apply_translation(center)
        surfaces.append(surface)
    camera = se3_exp([0.002, -0.001, 0.003, 0.003, 0.005, -0.002])
    frames = []
    for angle in (-0.4, 0.1, 0.5):
        cloud, _ = upper.model_cloud(robot, [angle + 0.01], surfaces)
        frames.append(DepthFrame([angle], transform_points(inverse(camera), cloud) / 1.004))

    def fit():
        return calibrate_upper(
            robot, surfaces, frames, np.eye(4), matching="triangle", estimate_depth_scale=True
        )

    def full_search(*args, **kwargs):
        kwargs.update(previous=(), anchor_links=None, cache=None)
        return _match_frame(*args, **kwargs)

    accelerated = fit()
    assert accelerated.initialization["used"] and accelerated.converged
    assert accelerated.diagnostics.rank == 8
    np.testing.assert_allclose(accelerated.offsets, [0.01], atol=1e-7)
    np.testing.assert_allclose(accelerated.chest_transform, camera, atol=1e-7)
    np.testing.assert_allclose(accelerated.depth_scale, 1.004, atol=1e-7)
    monkeypatch.setattr(upper, "_match_frame", full_search)
    np.testing.assert_equal(asdict(accelerated), asdict(fit()))


def test_independent_box_points_do_not_need_template_sample_coincidence():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    rng = np.random.default_rng(14)
    mesh = trimesh.creation.box(extents=[0.3, 0.15, 0.1])
    mesh.apply_translation([0.2, 0, 0])
    robot = Robot("base", [Joint("joint", "base", "arm", pose(), np.array([0, 0, 1.0]))])
    # Deliberately useless template sample locations: exact matching uses mesh.
    surface = Surface("arm", [[10.0, 10.0, 10.0]], [[1.0, 0, 0]], mesh)
    frames = []
    delta = 0.012
    for angle in (-0.4, 0.0, 0.5):
        triangles = mesh.triangles[rng.integers(0, len(mesh.faces), 200)]
        uv = rng.random((200, 2))
        uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
        local = (
            triangles[:, 0]
            + uv[:, :1] * (triangles[:, 1] - triangles[:, 0])
            + uv[:, 1:] * (triangles[:, 2] - triangles[:, 0])
        )
        points = transform_points(robot.fk([angle + delta])["arm"], local)
        frames.append(DepthFrame(np.array([angle]), points))
    result = calibrate_upper(
        robot, [surface], frames, np.eye(4), matching="triangle", estimate_camera=False
    )
    assert result.success and result.converged
    np.testing.assert_allclose(result.offsets, [delta], atol=1e-7)
    assert result.diagnostics.rank == 1
    assert result.rms_m < 1e-8
    multiscale = calibrate_upper(
        robot,
        [surface],
        frames,
        np.eye(4),
        matching="triangle",
        estimate_camera=False,
        distance_schedule=[0.03, 0.003],
    )
    assert multiscale.converged
    levels = [h["distance_schedule_level"] for h in multiscale.history]
    assert levels.count(0) >= 3  # Correct first; do not discard observations by a timer.
    assert levels[-1] == 1
