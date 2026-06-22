"""PID primitives and a cascaded flight controller for the quadrotor.

The flight controller mirrors the servo architecture of the reference
work: an outer position loop produces attitude set-points, which an
inner attitude loop tracks. Altitude and yaw are controlled directly.

    position error -> desired roll/pitch -> attitude PID -> moments
    altitude error -> thrust
    yaw error      -> yaw moment
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .parameters import QuadrotorParameters


class PID:
    """Single-axis PID regulator with output and integral clamping.

    Implements ``u = Kp e + Ki integral(e) + Kd de/dt`` with an
    anti-windup clamp on the integral term.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        output_limit: float | None = None,
        integral_limit: float | None = None,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.integral_limit = integral_limit
        self._integral = 0.0
        self._prev_error = 0.0

    def reset(self) -> None:
        """Clear the accumulated integral and the stored previous error."""
        self._integral = 0.0
        self._prev_error = 0.0

    def update(self, error: float, dt: float) -> float:
        """Return the control output for the current error over step ``dt``."""
        self._integral += error * dt
        if self.integral_limit is not None:
            self._integral = float(
                np.clip(self._integral, -self.integral_limit, self.integral_limit)
            )

        derivative = (error - self._prev_error) / dt if dt > 0 else 0.0
        self._prev_error = error

        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        if self.output_limit is not None:
            output = float(np.clip(output, -self.output_limit, self.output_limit))
        return output


@dataclass
class ControllerGains:
    """Tuning gains for every loop of the cascaded controller."""

    altitude: tuple[float, float, float] = (8.0, 1.5, 6.0)
    position: tuple[float, float, float] = (0.18, 0.0, 0.32)
    roll: tuple[float, float, float] = (0.06, 0.0, 0.012)
    pitch: tuple[float, float, float] = (0.06, 0.0, 0.012)
    yaw: tuple[float, float, float] = (0.6, 0.0, 0.12)


@dataclass
class FlightController:
    """Cascaded PID flight controller producing the four control inputs."""

    params: QuadrotorParameters = field(default_factory=QuadrotorParameters)
    gains: ControllerGains = field(default_factory=ControllerGains)
    max_tilt: float = np.deg2rad(20.0)

    def __post_init__(self) -> None:
        weight = self.params.mass * self.params.gravity
        self._alt = PID(*self.gains.altitude, output_limit=weight * 2.0, integral_limit=weight)
        self._pos_x = PID(*self.gains.position, output_limit=self.max_tilt)
        self._pos_y = PID(*self.gains.position, output_limit=self.max_tilt)
        self._roll = PID(*self.gains.roll, output_limit=0.5)
        self._pitch = PID(*self.gains.pitch, output_limit=0.5)
        self._yaw = PID(*self.gains.yaw, output_limit=0.5)

    def reset(self) -> None:
        for pid in (self._alt, self._pos_x, self._pos_y, self._roll, self._pitch, self._yaw):
            pid.reset()

    def control(self, state: np.ndarray, setpoint: np.ndarray, dt: float) -> np.ndarray:
        """Compute control inputs ``[u1, u2, u3, u4]``.

        Parameters
        ----------
        state:
            Current 12-element state vector.
        setpoint:
            Desired ``[x, y, z, yaw]``.
        dt:
            Time step, s.
        """
        p = self.params
        x, y, z = state[0], state[1], state[2]
        roll, pitch, yaw = state[6], state[7], state[8]
        target_x, target_y, target_z, target_yaw = setpoint

        # Altitude loop -> thrust (feed-forward gravity compensation).
        weight = p.mass * p.gravity
        thrust = weight + self._alt.update(target_z - z, dt)
        # Account for the tilt so vertical thrust is preserved.
        tilt = max(np.cos(roll) * np.cos(pitch), 0.5)
        u1 = float(np.clip(thrust / tilt, 0.0, weight * 3.0))

        # Outer position loop -> desired roll/pitch (rotated into body yaw).
        ax = self._pos_x.update(target_x - x, dt)
        ay = self._pos_y.update(target_y - y, dt)
        desired_pitch = ax * np.cos(yaw) + ay * np.sin(yaw)
        desired_roll = ax * np.sin(yaw) - ay * np.cos(yaw)
        desired_pitch = float(np.clip(desired_pitch, -self.max_tilt, self.max_tilt))
        desired_roll = float(np.clip(desired_roll, -self.max_tilt, self.max_tilt))

        # Inner attitude loop -> moments.
        u2 = self._roll.update(desired_roll - roll, dt)
        u3 = self._pitch.update(desired_pitch - pitch, dt)
        u4 = self._yaw.update(_wrap_angle(target_yaw - yaw), dt)

        return np.array([u1, u2, u3, u4])


def _wrap_angle(angle: float) -> float:
    """Wrap an angle to the range ``[-pi, pi]``."""
    return (angle + np.pi) % (2 * np.pi) - np.pi
