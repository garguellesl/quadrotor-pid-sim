"""Waypoint example: fly a square path at constant altitude."""

import numpy as np

from quadrotor_sim import simulate
from quadrotor_sim.plotting import plot_tracking, plot_trajectory_3d

WAYPOINTS = [
    (0.0, 0.0),
    (2.0, 0.0),
    (2.0, 2.0),
    (0.0, 2.0),
    (0.0, 0.0),
]
LEG_TIME = 5.0
ALTITUDE = 2.0


def reference(t: float) -> np.ndarray:
    leg = min(int(t // LEG_TIME), len(WAYPOINTS) - 1)
    x, y = WAYPOINTS[leg]
    return np.array([x, y, ALTITUDE, 0.0])


def main() -> None:
    duration = LEG_TIME * len(WAYPOINTS)
    result = simulate(reference=reference, duration=duration)
    err = np.linalg.norm(result.position[-1, :2] - np.array(WAYPOINTS[-1]))
    print(f"Final horizontal error: {err:.3f} m")
    plot_tracking(result, path="waypoint_tracking.png")
    plot_trajectory_3d(result, path="waypoint_path3d.png")
    print("Saved waypoint_tracking.png and waypoint_path3d.png")


if __name__ == "__main__":
    main()
