from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares

from omnicalib import motion
from omnicalib.assets import load_asset_config
from omnicalib.geometry import pose, so3_exp
from omnicalib.kinematics import Joint, Robot
from omnicalib.motion import _three_point_jacobian, sample_reaching_poses, solve_ik


@pytest.mark.parametrize("at_limits", [False, True])
def test_three_point_ik_matches_scipy_including_tight_limits(at_limits):
    q = np.array([2.85, -1.17, 0.0, 0.25, -0.01, 0.98])
    lower, upper = q - 1, q + 1
    if at_limits:
        # Test both one-sided directions, shortened central steps and a
        # shortened one-sided step in a range narrower than the default h.
        lower[0], upper[1] = q[0], q[1]
        lower[2:5] = q[2:5] - [3e-6, 1e-6, 4e-6]
        upper[2:5] = q[2:5] + [4e-6, 4e-6, 1e-6]

    def residuals(states):
        assert np.all((lower <= states) & (states <= upper))
        return np.concatenate((states**2 + 0.4 * states, 0.001 * states), axis=-1)

    reference = least_squares(residuals, q, jac="3-point", bounds=(lower, upper), max_nfev=1)
    actual = _three_point_jacobian(residuals, reference.x, lower, upper)
    np.testing.assert_array_equal(actual, reference.jac)


def test_batched_reaching_matches_custom_scalar_model_at_limits():
    class ScalarRobot(Robot):
        calls = 0

        def fk(self, q, names=None):
            self.calls += 1
            return super().fk(q, names)

    x, y, z = np.eye(3)
    joints = [
        Joint("spin", "base", "arm", pose(), z, lower=-0.7, upper=1.1),
        Joint("slide", "arm", "tip", pose(translation=x), y, "prismatic", -0.1, 0.2),
        Joint("mirror", "base", "hand", pose(), z, mimic="spin", multiplier=-0.3),
    ]
    robot, custom = Robot("base", joints), ScalarRobot("base", joints)
    poses = robot.fk([0.55, -0.06])
    targets = {link: poses[link] for link in ("hand", "tip")}
    for budget in (1, 40):
        reference = solve_ik(custom, targets, [-0.7, 0.2], max_nfev=budget)
        actual = solve_ik(robot, targets, [-0.7, 0.2], max_nfev=budget)
        assert reference.success == actual.success == (budget > 1)
        np.testing.assert_array_equal(actual.q, reference.q)
        assert actual.position_errors_m == reference.position_errors_m
        assert actual.rotation_errors_rad == reference.rotation_errors_rad
    assert custom.calls > 2


def test_large_ik_workspace_falls_back_to_individual_perturbations(monkeypatch):
    robot = Robot("base", [Joint("bend", "base", "tip", pose(), np.array([0.0, 1, 0]))])
    targets = {"tip": robot.fk([0.4])["tip"]}
    batch = solve_ik(robot, targets)
    monkeypatch.setattr(motion, "_MAX_BATCH_TRANSFORMS", 1)
    monkeypatch.setattr(motion, "_batch_fk", lambda *_: pytest.fail("batch exceeds workspace"))
    scalar = solve_ik(robot, targets)
    assert scalar.success and batch.success
    np.testing.assert_array_equal(batch.q, scalar.q)


def test_marvin_dual_reaching_ik_respects_limits_and_targets():
    root = Path(__file__).resolve().parents[1]
    if not (root.parent / "HumanoidAssets/Marvin_M6_S_CCS_696_V4.0").exists():
        pytest.skip("Marvin assets not installed")
    config, _, robot = load_asset_config(root / "configs/marvin_dual.json")
    zero = robot.fk(np.zeros(14))
    targets = {
        entry["link"]: pose(
            so3_exp([0, 0, np.deg2rad(entry["orientation_z_delta_deg"])])
            @ zero[entry["link"]][:3, :3],
            entry["position"],
        )
        for entry in config["reaching_targets"]
    }
    result = solve_ik(robot, targets)
    assert result.success
    assert max(result.position_errors_m.values()) < 1e-5
    by_name = {j.name: j for j in robot.joints}
    assert all(
        by_name[name].lower <= q <= by_name[name].upper
        for name, q in zip(robot.active_names, result.q, strict=True)
    )
    generated = sample_reaching_poses(robot, targets, 3, seed=9)
    assert generated.shape == (3, 14)
    assert np.linalg.norm(generated[0] - generated[-1]) > 0.01
