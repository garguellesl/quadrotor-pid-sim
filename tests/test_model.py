"""Tests for the quadrotor dynamics model and motor mixing."""

import numpy as np

from quadrotor_sim import Quadrotor, QuadrotorParameters
from quadrotor_sim.model import STATE_SIZE


def test_hover_speed_balances_gravity():
    quad = Quadrotor()
    w_hover = quad.params.hover_rotor_speed()
    controls = quad.mixer(np.full(4, w_hover))
    weight = quad.params.mass * quad.params.gravity
    # Total thrust must equal weight, with no residual moments.
    assert np.isclose(controls[0], weight)
    assert np.allclose(controls[1:], 0.0, atol=1e-9)


def test_mixer_inverse_roundtrip():
    quad = Quadrotor()
    speeds = np.array([400.0, 420.0, 380.0, 410.0])
    controls = quad.mixer(speeds)
    recovered = quad.inverse_mixer(controls)
    assert np.allclose(speeds, recovered, atol=1e-6)


def test_free_fall_acceleration():
    quad = Quadrotor()
    state = np.zeros(STATE_SIZE)
    deriv = quad.derivatives(state, np.zeros(4))
    # With zero thrust the only vertical acceleration is gravity.
    assert np.isclose(deriv[5], -quad.params.gravity)


def test_hover_is_equilibrium():
    quad = Quadrotor()
    state = np.zeros(STATE_SIZE)
    weight = quad.params.mass * quad.params.gravity
    deriv = quad.derivatives(state, np.array([weight, 0.0, 0.0, 0.0]))
    assert np.allclose(deriv, 0.0, atol=1e-9)


def test_custom_parameters_change_hover_speed():
    light = Quadrotor(QuadrotorParameters(mass=0.5))
    heavy = Quadrotor(QuadrotorParameters(mass=2.0))
    assert light.params.hover_rotor_speed() < heavy.params.hover_rotor_speed()
