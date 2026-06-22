"""Matplotlib helpers to visualise a :class:`SimulationResult`."""

from __future__ import annotations

import numpy as np

from .simulator import SimulationResult


def plot_tracking(result: SimulationResult, path: str | None = None):
    """Plot altitude, position and attitude tracking over time.

    Returns the Matplotlib figure. If ``path`` is given the figure is
    also saved to disk.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = result.time
    pos = result.position
    att = np.rad2deg(result.attitude)
    sp = result.setpoints

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle("Quadrotor closed-loop tracking", fontsize=13)

    axes[0, 0].plot(t, pos[:, 2], label="altitude z")
    axes[0, 0].plot(t, sp[:, 2], "--", label="z setpoint")
    axes[0, 0].set_title("Altitude")
    axes[0, 0].set_xlabel("time [s]")
    axes[0, 0].set_ylabel("z [m]")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t, pos[:, 0], label="x")
    axes[0, 1].plot(t, pos[:, 1], label="y")
    axes[0, 1].plot(t, sp[:, 0], "--", label="x setpoint")
    axes[0, 1].plot(t, sp[:, 1], "--", label="y setpoint")
    axes[0, 1].set_title("Horizontal position")
    axes[0, 1].set_xlabel("time [s]")
    axes[0, 1].set_ylabel("position [m]")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(t, att[:, 0], label="roll")
    axes[1, 0].plot(t, att[:, 1], label="pitch")
    axes[1, 0].plot(t, att[:, 2], label="yaw")
    axes[1, 0].set_title("Attitude")
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 0].set_ylabel("angle [deg]")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(t, result.controls[:, 0], label="thrust u1 [N]")
    axes[1, 1].set_title("Total thrust command")
    axes[1, 1].set_xlabel("time [s]")
    axes[1, 1].set_ylabel("u1 [N]")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if path:
        fig.savefig(path, dpi=120)
    return fig


def plot_trajectory_3d(result: SimulationResult, path: str | None = None):
    """Plot the 3D flight path. Returns (and optionally saves) the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)

    pos = result.position
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], lw=1.5)
    ax.scatter(pos[0, 0], pos[0, 1], pos[0, 2], c="green", s=40, label="start")
    ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], c="red", s=40, label="end")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("Flight path")
    ax.legend()
    if path:
        fig.savefig(path, dpi=120)
    return fig
