"""Trapezoidal profiles retain finite coordinates and final-blend precision."""

from decimal import Decimal, localcontext

import numpy as np
import numpy.testing as nt
import pytest

from roboticstoolbox import mtraj, trapezoidal, trapezoidal_func


@pytest.mark.parametrize("direction", [-1.0, 1.0])
@pytest.mark.parametrize("duration", [0.5, 3.0, 10.0])
@pytest.mark.parametrize("velocity_ratio", [None, 1.25, 2.0])
def test_final_coordinate_is_preserved(
    direction: float, duration: float, velocity_ratio: float | None
) -> None:
    q0, qf = direction, direction * 1e-12
    velocity = (
        None if velocity_ratio is None else abs(qf - q0) / duration * velocity_ratio
    )
    profile = trapezoidal_func(q0, qf, duration, V=velocity)

    position, speed, _ = profile(duration)

    nt.assert_equal(position, qf)
    nt.assert_allclose(speed, 0.0, rtol=0, atol=0)


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_final_blend_matches_high_precision_motion(direction: float) -> None:
    q0, qf = direction, direction * 1e-12
    times = np.array([[2.5, 3.0 - 1e-4], [3.0 - 1e-8, np.nextafter(3.0, 0.0)]])
    position, speed, acceleration = trapezoidal_func(q0, qf, 3.0)(times)

    # For T=3, the default profile has one-second blends and a=(qf-q0)/2.
    # Evaluate the expanded polynomial with 80 decimal digits to retain its
    # small residual; the public result is compared in ordinary float64.
    with localcontext() as context:
        context.prec = 80
        start, goal = Decimal.from_float(q0), Decimal.from_float(qf)
        a = (goal - start) / 2
        expected_position = []
        expected_speed = []
        for t in times.flat:
            td = Decimal.from_float(float(t))
            expected_position.append(
                float(goal - a * 9 / 2 + a * 3 * td - a * td**2 / 2)
            )
            expected_speed.append(float(a * 3 - a * td))

    nt.assert_allclose(
        position, np.reshape(expected_position, times.shape), rtol=2e-14, atol=0
    )
    nt.assert_allclose(
        speed, np.reshape(expected_speed, times.shape), rtol=2e-14, atol=0
    )
    nt.assert_allclose(acceleration, (q0 - qf) / 2, rtol=2e-14, atol=0)


@pytest.mark.parametrize("direction", [-1.0, 1.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_large_finite_coordinates_have_finite_linear_segment(
    direction: float, reverse: bool
) -> None:
    q0, qf = direction * 1e308, direction * 1.1e308
    if reverse:
        q0, qf = qf, q0
    times = np.array([0.4, 0.5, 0.6])

    with np.errstate(over="raise", invalid="raise"):
        position, speed, acceleration = trapezoidal_func(q0, qf, 1.0)(times)

    # Integrating the constant velocity from the midpoint avoids adding the
    # two large endpoints in the reference calculation.
    midpoint = q0 / 2 + qf / 2
    expected_velocity = (qf - q0) * 1.5
    expected_position = midpoint + expected_velocity * (times - 0.5)
    nt.assert_allclose(position, expected_position, rtol=3e-15, atol=0)
    nt.assert_allclose(speed, expected_velocity, rtol=3e-15, atol=0)
    nt.assert_equal(acceleration, np.zeros_like(times))


def test_multiaxis_trajectory_keeps_small_targets_at_a_shifted_time_origin() -> None:
    start = np.array([1.0, -2.0])
    goal = np.array([1e-12, -1e-12])
    times = np.linspace(10.0, 13.0, 31)

    trajectory = mtraj(trapezoidal, start, goal, times)

    nt.assert_equal(trajectory.t, times)
    nt.assert_equal(trajectory.q[0], start)
    nt.assert_equal(trajectory.q[-1], goal)
    nt.assert_equal(trajectory.qd[-1], np.zeros(2))
