"""Rigid-body dynamics of an X-configuration quadrotor.

The model uses the simplified equations of a quadrotor seen as a rigid
body with six degrees of freedom. Two reference frames are involved:

* Earth (inertial) frame  -> linear and angular position.
* Body frame              -> the four control inputs act here.

The four control inputs (the "mandos") are produced from the squared
rotor speeds through the motor-mixing matrix:

    u1 = b (w1^2 + w2^2 + w3^2 + w4^2)              total thrust
    u2 = b L (-w1^2 + w2^2 + w3^2 - w4^2)           roll  moment
    u3 = b L (-w1^2 - w2^2 + w3^2 + w4^2)           pitch moment
    u4 = d (w1^2 - w2^2 + w3^2 - w4^2)              yaw   moment

The translational dynamics keep the small-angle assumption only for the
attitude controller; the plant itself integrates the full nonlinear
rotation of the thrust vector so the simulation stays realistic.
"""

from __future__ import annotations

import numpy as np

from .parameters import QuadrotorParameters

# State vector layout (length 12):
#   0:3   position    x, y, z          (Earth frame, m)
#   3:6   velocity    vx, vy, vz       (Earth frame, m/s)
#   6:9   attitude    roll, pitch, yaw (rad)
#   9:12  body rates  p, q, r          (rad/s)
STATE_SIZE = 12


class Quadrotor:
    """Continuous-time dynamics of a quadrotor airframe."""

    def __init__(self, params: QuadrotorParameters | None = None) -> None:
        self.params = params or QuadrotorParameters()

    def mixer(self, rotor_speeds: np.ndarray) -> np.ndarray:
        """Convert four rotor speeds (rad/s) into the four control inputs.

        Returns the array ``[u1, u2, u3, u4]`` = thrust, roll, pitch, yaw.
        """
        p = self.params
        w = np.asarray(rotor_speeds, dtype=float)
        w2 = w * w
        u1 = p.thrust_coeff * (w2[0] + w2[1] + w2[2] + w2[3])
        u2 = p.thrust_coeff * p.arm_length * (-w2[0] + w2[1] + w2[2] - w2[3])
        u3 = p.thrust_coeff * p.arm_length * (-w2[0] - w2[1] + w2[2] + w2[3])
        u4 = p.drag_coeff * (w2[0] - w2[1] + w2[2] - w2[3])
        return np.array([u1, u2, u3, u4])

    def inverse_mixer(self, controls: np.ndarray) -> np.ndarray:
        """Convert control inputs ``[u1, u2, u3, u4]`` into rotor speeds.

        Solves the mixing matrix for the squared rotor speeds and returns
        the (clipped, non-negative) rotor speeds in rad/s.
        """
        p = self.params
        u1, u2, u3, u4 = controls
        b, d, length = p.thrust_coeff, p.drag_coeff, p.arm_length

        w1_sq = u1 / (4 * b) - u2 / (4 * b * length) - u3 / (4 * b * length) + u4 / (4 * d)
        w2_sq = u1 / (4 * b) + u2 / (4 * b * length) - u3 / (4 * b * length) - u4 / (4 * d)
        w3_sq = u1 / (4 * b) + u2 / (4 * b * length) + u3 / (4 * b * length) + u4 / (4 * d)
        w4_sq = u1 / (4 * b) - u2 / (4 * b * length) + u3 / (4 * b * length) - u4 / (4 * d)

        squared = np.clip(np.array([w1_sq, w2_sq, w3_sq, w4_sq]), 0.0, None)
        speeds = np.sqrt(squared)
        return np.clip(speeds, 0.0, p.max_rotor_speed)

    def derivatives(self, state: np.ndarray, controls: np.ndarray) -> np.ndarray:
        """Return the time derivative of the state for given control inputs.

        Parameters
        ----------
        state:
            Current 12-element state vector.
        controls:
            Control inputs ``[u1, u2, u3, u4]`` (thrust, roll, pitch, yaw).
        """
        p = self.params
        roll, pitch, yaw = state[6], state[7], state[8]
        wx, wy, wz = state[9], state[10], state[11]
        u1, u2, u3, u4 = controls

        c_roll, s_roll = np.cos(roll), np.sin(roll)
        c_pitch, s_pitch = np.cos(pitch), np.sin(pitch)
        c_yaw, s_yaw = np.cos(yaw), np.sin(yaw)

        # Translational dynamics: thrust acts along the body z-axis,
        # rotated into the Earth frame, with gravity pulling down.
        accel_x = (s_yaw * s_roll + c_yaw * s_pitch * c_roll) * u1 / p.mass
        accel_y = (-c_yaw * s_roll + s_yaw * s_pitch * c_roll) * u1 / p.mass
        accel_z = -p.gravity + (c_pitch * c_roll) * u1 / p.mass

        # Rotational dynamics (Euler) with gyroscopic cross terms.
        d_wx = ((p.inertia_yy - p.inertia_zz) * wy * wz + u2) / p.inertia_xx
        d_wy = ((p.inertia_zz - p.inertia_xx) * wx * wz + u3) / p.inertia_yy
        d_wz = ((p.inertia_xx - p.inertia_yy) * wx * wy + u4) / p.inertia_zz

        deriv = np.zeros(STATE_SIZE)
        deriv[0:3] = state[3:6]                 # position rate = velocity
        deriv[3:6] = [accel_x, accel_y, accel_z]
        deriv[6:9] = [wx, wy, wz]               # small-angle attitude rate
        deriv[9:12] = [d_wx, d_wy, d_wz]
        return deriv
