import numpy as np
import pytest

from omnicalib.geometry import pose, transform_points
from omnicalib.kinematics import Joint, Robot, _batch_fk, _rotation_screw
from omnicalib.observability import jacobian


def test_rotation_screw_matches_spatial_cross_product_exactly():
    rng = np.random.default_rng(210)
    for axis, origin in rng.normal(size=(32, 2, 3)):
        expected = np.concatenate((-np.cross(axis, origin), axis))
        np.testing.assert_array_equal(_rotation_screw(axis, origin), expected)


def test_partial_fk_keeps_mimic_sources_and_per_frame_positions_on_unused_branches():
    x, y, z = np.eye(3)
    robot = Robot(
        "base",
        [
            Joint("motor", "base", "unused_rotor", pose(), z),
            Joint("travel", "base", "unused_slide", pose(), x, "prismatic"),
            Joint("mount", "base", "anchor", pose(translation=x), y, "fixed"),
            Joint("wrist", "anchor", "hand", pose(), z, mimic="motor", multiplier=-0.5),
            Joint("grip", "hand", "finger", pose(), y, "prismatic", mimic="travel"),
            Joint("tip", "finger", "target", pose(translation=z), x, "fixed"),
        ],
    ).select(["motor"], {"travel": 0.1})
    subset = robot._for_links(["target"])
    assert subset.active_names == robot.active_names
    assert subset.calibration_independent_links() == {"base", "anchor"}
    for q, fixed in [([0.0], None), ([0.37], {"travel": -0.21})]:
        transforms, jacobians = robot.fk_with_jacobian(q, fixed)
        actual, screws = subset.fk_with_jacobian(q, fixed)
        assert set(actual) == set(screws) == {"base", "anchor", "hand", "finger", "target"}
        assert set(transforms) - set(actual) == {"unused_rotor", "unused_slide"}
        for name in actual:
            np.testing.assert_array_equal(actual[name], transforms[name])
            np.testing.assert_array_equal(screws[name], jacobians[name])
        assert np.linalg.norm(screws["target"]) > 0
        assert not np.shares_memory(screws["target"], screws["finger"])
    assert set(subset._for_links(["base"]).fk([0.1])) == {"base"}
    with pytest.raises(ValueError, match="uncalibrated"):
        subset.fk([0.1], {"motor": 0.0})


def test_selected_screws_accumulate_mimic_chain_in_requested_column_order():
    x, y, z = np.eye(3)
    robot = Robot(
        "base",
        [
            Joint("motor", "base", "shoulder", pose(), z),
            Joint("reach", "shoulder", "elbow", pose(), x, "prismatic"),
            Joint("height", "elbow", "mount", pose(), z, "prismatic"),
            Joint("gear", "mount", "wrist", pose(), z, mimic="motor", multiplier=-2, offset=0.2),
            Joint("tip", "wrist", "tool", pose(translation=y), z, mimic="gear", multiplier=0.5),
            Joint(
                "park",
                "base",
                "anchor",
                pose(),
                y,
                "prismatic",
                mimic="tip",
                multiplier=0,
                offset=0.4,
            ),
        ],
    )
    selected = robot.select(["reach", "motor"])
    assert selected.calibration_independent_links() == {"base", "anchor"}
    q = np.array([0.25, 0.3])
    fixed = {"height": -0.1}
    full, dense = robot.fk_with_jacobian([q[1], q[0], fixed["height"]])
    poses, screws = selected.fk_with_jacobian(q, fixed)
    for link in full:
        np.testing.assert_array_equal(poses[link], full[link])
        np.testing.assert_array_equal(screws[link], dense[link][:, [1, 0]])
        assert screws[link].flags.f_contiguous
    np.testing.assert_array_equal(poses["anchor"][:3, 3], 0.4 * y)
    np.testing.assert_allclose(
        screws["tool"][3:], np.column_stack((np.zeros(3), -2 * z)), rtol=0, atol=1e-14
    )
    point = np.array([[0.4, 0.2, 0.1]])
    world = transform_points(poses["tool"], point)[0]
    analytic = screws["tool"][:3] + np.cross(screws["tool"][3:].T, world).T
    numeric = jacobian(lambda v: transform_points(selected.fk(v, fixed)["tool"], point)[0], q)
    np.testing.assert_allclose(analytic, numeric, atol=1e-8)


def test_batch_fk_keeps_selected_order_fixed_states_and_off_path_mimic_sources():
    x, y, z = np.eye(3)
    model = Robot(
        "base",
        [
            Joint("motor", "base", "unused", pose(), z, "continuous"),
            Joint("pin", "base", "mount", pose(translation=x), x, "fixed"),
            Joint("slide", "mount", "arm", pose(), x, "prismatic"),
            Joint("bend", "arm", "elbow", pose(), y),
            Joint("gear", "elbow", "hand", pose(), z, mimic="motor", multiplier=-2),
            Joint("jaw", "hand", "tool", pose(), x, "prismatic", mimic="gear", offset=0.1),
            Joint("stop", "base", "rest", pose(), y, mimic="pin", offset=0.2),
        ],
    )
    selected = model.select(["slide", "motor"], {"bend": 0.24, "motor": -0.9})
    rng = np.random.default_rng(708)
    for robot in (model, selected):
        states = rng.normal(size=(7, len(robot.active_names)))[:, ::-1]
        fixed = None if robot is model else [None, {"bend": 0.2}, {"bend": -0.7}] + [None] * 4
        for links in (["base"], ["arm"], ["rest", "tool"]):
            forward = _batch_fk(robot, links, fixed_positions=fixed)
            batch = forward(states)
            poses, screws = forward(states, with_jacobians=True)
            assert "unused" not in batch
            for i, q in enumerate(states):
                if fixed is None:
                    expected, jac = robot.fk_with_jacobian(q)
                else:
                    expected, jac = robot.fk_with_jacobian(q, fixed[i])
                for link, matrices in batch.items():
                    np.testing.assert_array_equal(matrices[i], expected[link])
                    np.testing.assert_array_equal(poses[link][i], expected[link])
                    np.testing.assert_array_equal(screws[link][i], jac[link])
                    assert screws[link][i].strides == jac[link].strides


def test_batch_fk_preserves_per_frame_position_checks():
    model = Robot("base", [Joint("motor", "base", "arm", pose(), np.array([0, 0, 1]))])
    fixed = [None, {"motor": 0.2}]
    with pytest.raises(ValueError, match="selected-joint model"):
        _batch_fk(model, fixed_positions=fixed)
    with pytest.raises(ValueError, match="uncalibrated"):
        _batch_fk(model.select(["motor"]), fixed_positions=fixed)
    with pytest.raises(ValueError, match="finite joint vector"):
        _batch_fk(model)(np.array([[0.2], [np.nan]]))


def test_urdf_origin_axis_and_mimic(tmp_path):
    path = tmp_path / "test.urdf"
    path.write_text("""<robot name="test">
      <link name="root"/><link name="arm"/><link name="tool"/>
      <joint name="rotation" type="revolute">
        <parent link="root"/><child link="arm"/>
        <origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/><axis xyz="0 0 2"/>
      </joint>
      <joint name="slide" type="prismatic">
        <parent link="arm"/><child link="tool"/><axis xyz="1 0 0"/>
        <mimic joint="rotation" multiplier="2" offset="0.1"/>
      </joint>
    </robot>""")
    robot = Robot.from_urdf(path)
    assert robot.active_names == ["rotation"]
    transforms = robot.fk([0.0])
    np.testing.assert_allclose(transforms["tool"][:3, 3], [1, 0.1, 0], atol=1e-12)
    with pytest.raises(ValueError):
        robot.select(["slide"])
    point = np.array([[0.3, -0.1, 0.2]])
    q = np.array([0.2])
    transforms, screws = robot.fk_with_jacobian(q)
    world = transform_points(transforms["tool"], point)[0]
    analytic = screws["tool"][:3] + np.cross(screws["tool"][3:].T, world).T
    numeric = jacobian(lambda x: transform_points(robot.fk(x)["tool"], point)[0], q)
    np.testing.assert_allclose(analytic, numeric, atol=1e-8)
