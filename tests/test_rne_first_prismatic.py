import numpy as np
import numpy.testing as nt
import pytest
from spatialmath import SE3

import roboticstoolbox as rtb
from roboticstoolbox.robot.frne import _C_AVAILABLE

pytestmark = pytest.mark.skipif(
    not _C_AVAILABLE, reason="requires the compiled inverse-dynamics extension"
)


def test_modified_dh_lift_has_no_angular_motion() -> None:
    robot = rtb.DHRobot(
        [
            rtb.PrismaticMDH(m=2, r=[0, 0, 0], I=np.zeros((3, 3))),
            rtb.RevoluteMDH(m=1, r=[0.5, 0, 0], I=np.zeros((3, 3))),
        ],
        gravity=[0, 0, -9.81],
    )
    q = [0.3, 0.4]
    qd = [0.5, 1.0]
    qdd = [2.0, 0.0]
    # Both masses accelerate vertically; the rotating arm has constant speed.
    nt.assert_allclose(robot.rne(q, qd, qdd), [3 * (2 + 9.81), 0], atol=1e-12)
    nt.assert_allclose(robot.inertia(q), np.diag([3, 0.25]), atol=1e-12)
    nt.assert_allclose(robot.rne(q, qd, qdd), robot.rne_python(q, qd, qdd), atol=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.4, np.pi / 2])
@pytest.mark.parametrize("qdd", [-2.0, 0.0, 3.0])
def test_modified_dh_lift_projects_gravity(alpha: float, qdd: float) -> None:
    base = SE3.RPY([0.2, -0.3, 0.4])
    gravity = np.array([1.2, -2.3, -9.81])
    robot = rtb.DHRobot(
        [rtb.PrismaticMDH(alpha=alpha, theta=0.3, m=2, I=np.zeros((3, 3)))],
        base=base,
        gravity=gravity,
    )
    axis = base.R @ SE3.Rx(alpha).R[:, 2]
    expected = 2 * (qdd - axis @ gravity)
    nt.assert_allclose(robot.rne([0.3], [0.7], [qdd]), [expected], atol=1e-12)


@pytest.mark.parametrize("gravity", [[1.2, -2.3, -9.81], [0.0, 0.0, -9.81]])
def test_standard_dh_lift_keeps_downstream_acceleration_separate(
    gravity: list[float],
) -> None:
    robot = rtb.DHRobot(
        [
            rtb.PrismaticDH(m=2, I=np.zeros((3, 3))),
            rtb.RevoluteDH(m=1, r=[0.5, 0, 0], I=np.zeros((3, 3))),
        ],
        gravity=gravity,
    )
    q = np.array([0.3, 0.4])
    qd = np.array([0.5, 1.0])
    qdd = np.array([2.0, 0.0])
    # The lift force is axial; gravity's in-plane moment drives the arm torque.
    expected = [
        3 * (qdd[0] - gravity[2]),
        0.5 * (np.sin(q[1]) * gravity[0] - np.cos(q[1]) * gravity[1]),
    ]
    nt.assert_allclose(robot.rne(q, qd, qdd), expected, atol=1e-12)
    nt.assert_allclose(robot.rne(q, qd, qdd), robot.rne_python(q, qd, qdd), atol=1e-12)


def test_p8_native_dynamics_match_python_with_rotated_base() -> None:
    robot = rtb.models.DH.P8()
    q = np.r_[0.1, -0.2, rtb.models.DH.Puma560().qn]
    rng = np.random.default_rng(1012)
    q = np.vstack([q, q + rng.uniform(-0.1, 0.1, 8)])
    qd = rng.uniform(-0.5, 0.5, q.shape)
    qdd = rng.uniform(-1.0, 1.0, q.shape)
    nt.assert_allclose(robot.rne(q, qd, qdd), robot.rne_python(q, qd, qdd), atol=1e-10)
    nt.assert_allclose(
        robot.gravload(q),
        robot.rne_python(q, np.zeros_like(q), np.zeros_like(q)),
        atol=1e-10,
    )
