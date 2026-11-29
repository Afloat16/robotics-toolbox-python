"""Zero-length Dubins segments must not insert reverse motion."""

import numpy as np
import pytest
from spatialmath import SE2

from roboticstoolbox import DubinsPlanner
from roboticstoolbox.mobile.DubinsPlanner import generate_local_course


@pytest.mark.parametrize("start", [(0.0, 0.0, 0.0), (3.0, -4.0, 0.7)])
@pytest.mark.parametrize("curvature", [0.5, 1.0, 2.0])
def test_straight_path_never_reverses(
    start: tuple[float, ...], curvature: float
) -> None:
    goal = (SE2(start) * SE2(2, 0, 0)).xyt()
    path, _ = DubinsPlanner(curvature).query(start, goal)
    direction = np.array([np.cos(start[2]), np.sin(start[2])])
    progress = (path[:, :2] - start[:2]) @ direction
    assert np.min(progress) >= -1e-12
    assert np.min(np.diff(progress)) >= -1e-12
    assert progress[-1] == pytest.approx(2)


@pytest.mark.parametrize("curvature", [0.5, 1.0, 2.0])
def test_empty_middle_segment_does_not_reverse_arc_samples(curvature: float) -> None:
    lengths = [np.pi / 2, 0.0, np.pi / 2]
    x, y, yaw, _ = generate_local_course(
        np.pi, lengths, ["L", "S", "L"], curvature, 0.1
    )
    assert np.min(np.diff(yaw)) >= -1e-12
    np.testing.assert_allclose(
        [x[-1], y[-1], yaw[-1]], [0, 2 / curvature, np.pi], atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(x) ** 2 + (np.asarray(y) - 1 / curvature) ** 2,
        1 / curvature**2,
        atol=1e-12,
    )


def test_stationary_course_still_contains_start() -> None:
    start = (3.0, -4.0, 0.7)
    path, status = DubinsPlanner().query(start, start)
    assert len(path) > 0
    np.testing.assert_allclose(path, np.tile(start, (len(path), 1)))
    assert status.length == 0
