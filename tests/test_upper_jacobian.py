import numpy as np
import pytest

from omnicalib import upper
from omnicalib.observability import jacobian
from omnicalib.synthetic import upper_problem
from omnicalib.upper import _cross_rows, _MatchGroup, _UpperObjective


def test_equal_length_cross_products_match_numpy():
    rng = np.random.default_rng(702)
    a, b = rng.normal(size=(2, 25, 6))[:, :, ::2]
    np.testing.assert_array_equal(_cross_rows(a, b), np.cross(a, b))


def test_frame_cache_reuses_only_matching_offsets_and_streams_above_budget(monkeypatch):
    robot, _, frames, _, _, _ = upper_problem()
    batch = upper._FrameKinematics(robot, frames)
    offsets = np.zeros(len(robot.active_names))
    first = batch(offsets)
    assert batch(offsets.copy()) is first
    # A solver may overwrite its own parameter vector between requests.
    offsets[0] = 0.32
    updated = list(batch(offsets, with_jacobian=True))
    assert not np.array_equal(first[0]["left_0"], updated[0][0]["left_0"])

    monkeypatch.setattr(upper, "_KINEMATICS_CACHE_BYTES", 0)
    streamed = upper._FrameKinematics(robot, frames)
    assert streamed.batch is None
    expected = streamed(offsets, with_jacobian=True)
    for actual, reference in zip(updated, expected, strict=True):
        for got, want in zip(actual, reference, strict=True):
            assert got.keys() == want.keys()
            for link in got:
                np.testing.assert_array_equal(got[link], want[link])


def test_pose_only_frame_cache_upgrades_at_the_same_offsets_and_discards_stale_screws():
    robot, _, frames, _, _, _ = upper_problem()
    lazy = upper._FrameKinematics(robot, frames, eager_jacobian=False)
    eager = upper._FrameKinematics(robot, frames)
    width = len(robot.active_names)
    for offsets in (np.zeros(width), np.linspace(-0.02, 0.01, width)):
        poses = lazy(offsets)
        assert lazy.screws is None and lazy(offsets.copy()) is poses
        upgraded = lazy(offsets, with_jacobian=True)
        expected = eager(offsets, with_jacobian=True)
        for pose, (transforms, screws), (ref, jac) in zip(poses, upgraded, expected, strict=True):
            for link in ref:
                np.testing.assert_array_equal(pose[link], ref[link])
                np.testing.assert_array_equal(transforms[link], ref[link])
                np.testing.assert_array_equal(screws[link], jac[link])


@pytest.mark.parametrize("count", [1, 3])
def test_residual_only_defers_and_refreshes_the_jacobian(monkeypatch, count):
    robot, surfaces, frames, nominal, _, _ = upper_problem()
    rng = np.random.default_rng(301)
    matches = []
    for frame in frames[:count]:
        groups = [
            _MatchGroup(s.link, s.points[:9], s.normals[:9], rng.uniform(0.2, 0.9, (9, 3)))
            for s in surfaces[:3]
        ]
        matches.append((frame, groups))
    objective = _UpperObjective(
        robot,
        matches,
        nominal,
        0.001,
        True,
        encoder_sigma_rad=0.003,
        estimate_depth_scale=True,
        point_noise_model="axial",
    )
    x = rng.normal(0, 0.01, objective.layout.size)
    objective.initialize_whitening(x)
    expected = objective.fun(x)
    expected_jacobian = objective.jac(x)
    other = objective.fun(-x)
    derivatives = upper.se3_pose_derivatives
    calls = []

    def record(*args):
        calls.append(1)
        return derivatives(*args)

    monkeypatch.setattr(upper, "se3_pose_derivatives", record)
    residual = objective.residual_only(x)
    np.testing.assert_array_equal(residual, expected)
    residual.fill(np.nan)
    np.testing.assert_array_equal(objective.residual_only(x), expected)
    assert not calls
    np.testing.assert_array_equal(objective.jac(x), expected_jacobian)
    np.testing.assert_array_equal(objective.residual_only(x), expected)
    np.testing.assert_array_equal(objective.jac(x), expected_jacobian)
    np.testing.assert_array_equal(objective.residual_only(-x), other)
    assert len(calls) == 1


@pytest.mark.parametrize("estimate_camera", [True, False])
@pytest.mark.parametrize("estimate_scale", [True, False])
@pytest.mark.parametrize("group_sizes", [(12,), (1, 3, 12)])
def test_articulated_point_plane_jacobian_at_nonzero_residual(
    estimate_camera, estimate_scale, group_sizes
):
    robot, surfaces, frames, nominal, _, _ = upper_problem()
    rng = np.random.default_rng(10)
    groups = []
    # Exercise both singleton and multi-point groups off the solution. The
    # six camera derivatives must broadcast over the points in each group.
    for i, surface in enumerate(surfaces):
        count = group_sizes[i % len(group_sizes)]
        groups.append(
            _MatchGroup(
                surface.link,
                surface.points[:count],
                surface.normals[:count],
                rng.normal(size=(count, 3)),
            )
        )
    # Keep frame/group order across a frame with no retained observations.
    matches = [(frames[0], groups[:3]), (frames[1], []), (frames[2], groups[3:])]
    objective = _UpperObjective(
        robot,
        matches,
        nominal,
        0.001,
        estimate_camera,
        estimate_depth_scale=estimate_scale,
    )
    x = rng.normal(0, 0.02, 14 + (6 if estimate_camera else 0) + int(estimate_scale))
    analytic = objective.jac(x)
    numeric = jacobian(objective.fun, x)
    np.testing.assert_allclose(analytic, numeric, atol=2e-5, rtol=1e-6)
    # Callers may mutate returned arrays (SciPy's robust loss does this).
    changed = objective.jac(x)
    changed[:] = 0.0
    np.testing.assert_array_equal(objective.jac(x), analytic)


def test_camera_batches_preserve_individual_products_and_group_order():
    robot, surfaces, frames, nominal, _, _ = upper_problem()
    rng = np.random.default_rng(108)
    groups = []
    # Cross the workspace boundary, include consecutive singletons and
    # keep a single group that is larger than the usual combined batch.
    for i, count in enumerate((2, 9, 1, 1, 23, 4073, 3, 4097)):
        points, normals, observed = rng.normal(size=(3, count, 3))
        groups.append(_MatchGroup(surfaces[i % len(surfaces)].link, points, normals, observed))

    def objective(selected):
        return _UpperObjective(
            robot, [(frames[0], selected)], nominal, 0.001, True, estimate_depth_scale=True
        )

    combined = objective(groups)
    individual = [objective([g]) for g in groups]
    x = rng.normal(0, 0.02, combined.layout.size)
    np.testing.assert_array_equal(combined.fun(x), np.concatenate([o.fun(x) for o in individual]))
    np.testing.assert_array_equal(combined.jac(x), np.concatenate([o.jac(x) for o in individual]))
