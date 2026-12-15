import numpy as np

from omnicalib.geometry import pose
from omnicalib.kinematics import Joint, Robot
from omnicalib.upper import DepthFrame, Surface, _match_frame, _trim_limit


def test_trim_limit_matches_linear_quantile_including_adjacent_floats():
    rng = np.random.default_rng(992)
    for size in (1, 2, 9, 10, 11, 40, 513):
        for distances in (
            rng.uniform(0.0, 0.1, size),
            rng.integers(0, 4, size).astype(float),
            rng.choice([0.1, np.nextafter(0.1, 1.0)], size),
        ):
            original = distances.copy()
            for fraction in (0.1, 0.25, 0.5, 0.66, 1e-22, np.nextafter(1.0, 0.0), np.float32(0.1)):
                expected = np.quantile(distances, 1 - fraction)
                assert _trim_limit(distances, fraction) == expected
            np.testing.assert_array_equal(distances, original)


def test_linkwise_trim_keeps_threshold_ties_and_original_frame_rows():
    robot = Robot("base", [])
    base = Surface("base", [[0.0, 0, 0]], [[0.0, 1.0, 0]])
    xs = [5, 1, 4, 2, 8, 2, 2, 2, 3, 1, 20]
    frame = DepthFrame([], [[x, 0, 0] for x in xs])
    groups = _match_frame(robot, [base], frame, [], np.eye(4), 10.0, "sampled", 0.5)
    assert len(groups) == 1
    np.testing.assert_array_equal(groups[0].rows, [1, 3, 5, 6, 7, 9])
    np.testing.assert_array_equal(groups[0].observed, frame.points_camera[groups[0].rows])


def test_linkwise_trimming_preserves_rare_informative_link():
    robot = Robot(
        "base", [Joint("q", "base", "hand", pose(translation=[1.0, 0, 0]), np.array([0.0, 0, 1.0]))]
    )
    base = Surface("base", [[0.0, 0, 0]], [[0.0, 1.0, 0]])
    hand = Surface("hand", [[0.0, 0, 0]], [[0.0, 1.0, 0]])
    points = np.r_[np.tile([[0.0, 0.0001, 0]], (100, 1)), np.tile([[1.0, 0.005, 0]], (5, 1))]
    frame = DepthFrame([0.0], points)
    protected = _match_frame(
        robot, [base, hand], frame, np.zeros(1), np.eye(4), 0.03, "sampled", 0.1, trim_scope="link"
    )
    global_trim = _match_frame(
        robot, [base, hand], frame, np.zeros(1), np.eye(4), 0.03, "sampled", 0.1, trim_scope="frame"
    )
    assert any(group.link == "hand" and len(group.observed) == 5 for group in protected)
    assert not any(group.link == "hand" for group in global_trim)
