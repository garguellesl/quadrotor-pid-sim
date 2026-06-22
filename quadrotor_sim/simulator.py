"""Fixed-step RK4 simulation loop tying the model and controller together."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .controller import FlightController
from .model import STATE_SIZE, Quadrotor


@dataclass
class SimulationResult:
    """Recorded trajectory of a simulation run."""

    time: np.ndarray            # (N,)
    states: np.ndarray          # (N, 12)
    controls: np.ndarray        # (N, 4)
    setpoints: np.ndarray       # (N, 4)

    @property
    def position(self) -> np.ndarray:
        return self.states[:, 0:3]

    @property
    def attitude(self) -> np.ndarray:
        return self.states[:, 6:9]


# A reference is a callable mapping time (s) -> desired [x, y, z, yaw].
Reference = Callable[[float], np.ndarray]


def _rk4_step(
    quad: Quadrotor, state: np.ndarray, controls: np.ndarray, dt: float
) -> np.ndarray:
    """Advance the state by one RK4 step holding controls constant."""
    k1 = quad.derivatives(state, controls)
    k2 = quad.derivatives(state + 0.5 * dt * k1, controls)
    k3 = quad.derivatives(state + 0.5 * dt * k2, controls)
    k4 = quad.derivatives(state + dt * k3, controls)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(
    reference: Reference,
    duration: float = 20.0,
    dt: float = 0.005,
    quad: Quadrotor | None = None,
    controller: FlightController | None = None,
    initial_state: np.ndarray | None = None,
) -> SimulationResult:
    """Run a closed-loop simulation and return the recorded trajectory.

    Parameters
    ----------
    reference:
        Callable returning the desired ``[x, y, z, yaw]`` for a given time.
    duration:
        Total simulated time, s.
    dt:
        Integration step, s.
    quad, controller:
        Optional pre-built plant and controller (defaults are created).
    initial_state:
        Optional 12-element initial state (defaults to rest at the origin).
    """
    quad = quad or Quadrotor()
    controller = controller or FlightController(params=quad.params)
    controller.reset()

    state = (
        np.zeros(STATE_SIZE) if initial_state is None else np.array(initial_state, dtype=float)
    )

    steps = int(round(duration / dt))
    times = np.zeros(steps + 1)
    states = np.zeros((steps + 1, STATE_SIZE))
    controls = np.zeros((steps + 1, 4))
    setpoints = np.zeros((steps + 1, 4))

    states[0] = state
    setpoints[0] = reference(0.0)

    for i in range(steps):
        t = i * dt
        target = reference(t)
        u = controller.control(state, target, dt)
        # Round-trip through the mixer so motor saturation is respected.
        rotor_speeds = quad.inverse_mixer(u)
        u_applied = quad.mixer(rotor_speeds)
        state = _rk4_step(quad, state, u_applied, dt)

        times[i + 1] = t + dt
        states[i + 1] = state
        controls[i + 1] = u_applied
        setpoints[i + 1] = target

    return SimulationResult(time=times, states=states, controls=controls, setpoints=setpoints)
