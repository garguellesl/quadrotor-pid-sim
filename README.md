# quadrotor-pid-sim

A physics-based flight simulator for an X-configuration quadrotor, controlled
by a cascaded PID architecture. The simulator integrates the full rigid-body
dynamics with RK4, applies realistic motor mixing and saturation, and tracks
position, altitude and yaw set-points.

The model and control structure follow the standard quadrotor formulation:
six-degree-of-freedom rigid-body equations, four control inputs (thrust, roll,
pitch and yaw moments) obtained from the squared rotor speeds, and a layered
controller where an outer position loop feeds attitude set-points to an inner
attitude loop.

![Closed-loop tracking of a square trajectory](docs/tracking.png)

## Features

- 12-state nonlinear rigid-body model (position, velocity, attitude, body rates).
- Motor mixing matrix and its inverse, with per-rotor speed saturation.
- Cascaded PID controller: altitude, horizontal position, roll, pitch and yaw,
  with anti-windup and output clamping.
- Fixed-step RK4 integrator with full trajectory recording.
- Plotting helpers (tracking dashboard and 3D flight path).
- Command-line interface and ready-to-run examples.
- Unit tests covering the model, the mixer round-trip and closed-loop behaviour.

## Installation

```bash
git clone https://github.com/garguellesl/quadrotor-pid-sim.git
cd quadrotor-pid-sim
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

```python
from quadrotor_sim import simulate
from quadrotor_sim.plotting import plot_tracking

# Take off and hold 2 m of altitude.
result = simulate(reference=lambda t: [0.0, 0.0, 2.0, 0.0], duration=12.0)
print("final altitude:", result.position[-1, 2])
plot_tracking(result, path="tracking.png")
```

A time-varying reference is just a function of time:

```python
import numpy as np

def reference(t):
    # Circle of radius 1 m at 2 m altitude.
    return np.array([np.cos(0.5 * t), np.sin(0.5 * t), 2.0, 0.0])

result = simulate(reference, duration=30.0)
```

## Command line

```bash
# Hover at 3 m and save a plot.
python -m quadrotor_sim.cli hover --altitude 3 --plot hover.png

# Fly to a single waypoint.
python -m quadrotor_sim.cli goto --x 2 --y 1 --z 2 --duration 18 --plot goto.png
```

## Examples

```bash
python -m examples.hover       # take off and hold altitude
python -m examples.waypoint    # fly a closed square path, saves a 3D plot
```

## Project layout

```
quadrotor_sim/
  parameters.py   physical parameters of the airframe
  model.py        rigid-body dynamics and motor mixing
  controller.py   PID primitive and cascaded flight controller
  simulator.py    RK4 integration loop and result container
  plotting.py     tracking and 3D trajectory plots
  cli.py          command-line interface
examples/         runnable scenarios
tests/            unit tests (pytest)
```

## Model summary

State vector (Earth frame for position and attitude, body frame for rates):

```
[ x  y  z   vx vy vz   roll pitch yaw   p q r ]
```

Control inputs from the squared rotor speeds `w_i`:

```
u1 = b (w1^2 + w2^2 + w3^2 + w4^2)            total thrust
u2 = b L (-w1^2 + w2^2 + w3^2 - w4^2)         roll moment
u3 = b L (-w1^2 - w2^2 + w3^2 + w4^2)         pitch moment
u4 = d (w1^2 - w2^2 + w3^2 - w4^2)            yaw moment
```

Default airframe parameters (a small research quadrotor):

| Symbol | Description | Value |
| --- | --- | --- |
| m | mass | 1.25 kg |
| L | arm length | 0.20 m |
| Ixx, Iyy | inertia about x, y | 0.002353 kg.m^2 |
| Izz | inertia about z | 0.004706 kg.m^2 |
| b | thrust coefficient | 2.92e-6 N.s^2 |
| d | drag coefficient | 1.112e-7 N.m.s^2 |

All parameters can be overridden through `QuadrotorParameters`.

## Tests

The tests are written for `pytest`:

```bash
pip install pytest
pytest
```

They check that the hover rotor speed balances gravity, that the mixer and its
inverse round-trip, that free fall produces `-g` vertical acceleration, and that
the closed loop reaches altitude and horizontal targets while staying stable.

## License

Released under the MIT License. See [LICENSE](LICENSE).
