"""Quadrotor flight dynamics and PID control simulator.

Public API
----------
>>> from quadrotor_sim import Quadrotor, FlightController, simulate
>>> result = simulate(lambda t: [0, 0, 2.0, 0], duration=10)
"""

from .controller import ControllerGains, FlightController, PID
from .model import Quadrotor
from .parameters import QuadrotorParameters
from .simulator import SimulationResult, simulate

__all__ = [
    "PID",
    "ControllerGains",
    "FlightController",
    "Quadrotor",
    "QuadrotorParameters",
    "SimulationResult",
    "simulate",
]

__version__ = "0.1.0"
