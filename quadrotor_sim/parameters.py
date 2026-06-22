"""Physical parameters of a standard X-configuration quadrotor.

The default values match the reference parameter table of a small
research quadrotor (mass ~1.25 kg, arm length 0.2 m). They can be
overridden when constructing :class:`QuadrotorParameters`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuadrotorParameters:
    """Container for the constant physical parameters of the airframe.

    Attributes
    ----------
    mass:
        Total mass of the quadrotor, kg.
    arm_length:
        Distance from the center of mass to a rotor axis, m.
    inertia_xx, inertia_yy, inertia_zz:
        Principal moments of inertia about the body axes, kg.m^2.
    rotor_inertia:
        Combined inertia of rotor + propeller + motor, kg.m^2.
    thrust_coeff:
        Aerodynamic thrust coefficient b, N.s^2.
    drag_coeff:
        Aerodynamic drag (torque) coefficient d, N.m.s^2.
    gravity:
        Gravitational acceleration, m/s^2.
    max_rotor_speed:
        Saturation limit for a single rotor angular speed, rad/s.
    """

    mass: float = 1.25
    arm_length: float = 0.2
    inertia_xx: float = 0.002353
    inertia_yy: float = 0.002353
    inertia_zz: float = 0.004706
    rotor_inertia: float = 2.0e-5
    thrust_coeff: float = 2.92e-6
    drag_coeff: float = 1.112e-7
    gravity: float = 9.81
    max_rotor_speed: float = 2000.0

    def hover_rotor_speed(self) -> float:
        """Rotor speed (rad/s) at which the four rotors balance gravity."""
        return ((self.mass * self.gravity) / (4.0 * self.thrust_coeff)) ** 0.5
