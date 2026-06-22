"""Tests for the PID primitive and the closed-loop flight controller."""

import numpy as np

from quadrotor_sim import PID, simulate


def test_pid_proportional_only():
    pid = PID(kp=2.0, ki=0.0, kd=0.0)
    assert np.isclose(pid.update(error=3.0, dt=0.1), 6.0)


def test_pid_output_limit():
    pid = PID(kp=100.0, ki=0.0, kd=0.0, output_limit=5.0)
    assert pid.update(error=10.0, dt=0.1) == 5.0
    assert pid.update(error=-10.0, dt=0.1) == -5.0


def test_pid_integral_accumulates():
    pid = PID(kp=0.0, ki=1.0, kd=0.0)
    first = pid.update(error=1.0, dt=1.0)
    second = pid.update(error=1.0, dt=1.0)
    assert second > first


def test_closed_loop_reaches_altitude():
    result = simulate(reference=lambda t: [0.0, 0.0, 2.0, 0.0], duration=12.0)
    final_z = result.position[-1, 2]
    assert abs(final_z - 2.0) < 0.1


def test_closed_loop_reaches_horizontal_target():
    result = simulate(reference=lambda t: [1.5, -1.0, 2.0, 0.0], duration=18.0)
    final_xy = result.position[-1, :2]
    assert np.linalg.norm(final_xy - np.array([1.5, -1.0])) < 0.2


def test_simulation_is_stable():
    result = simulate(reference=lambda t: [0.0, 0.0, 1.0, 0.0], duration=15.0)
    # No NaNs and the airframe never tips past 90 degrees.
    assert np.isfinite(result.states).all()
    assert np.abs(result.attitude[:, :2]).max() < np.pi / 2
