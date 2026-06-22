"""Hover example: take off and hold a target altitude of 2 m."""

from quadrotor_sim import simulate
from quadrotor_sim.plotting import plot_tracking


def main() -> None:
    result = simulate(reference=lambda t: [0.0, 0.0, 2.0, 0.0], duration=12.0)
    final_z = result.position[-1, 2]
    print(f"Final altitude: {final_z:.3f} m (target 2.000 m)")
    plot_tracking(result, path="hover_tracking.png")
    print("Saved hover_tracking.png")


if __name__ == "__main__":
    main()
