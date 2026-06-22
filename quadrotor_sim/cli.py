"""Command-line interface for the quadrotor simulator.

Examples
--------
    python -m quadrotor_sim.cli hover --altitude 3 --plot out.png
    python -m quadrotor_sim.cli goto --x 2 --y 1 --z 2 --duration 20
"""

from __future__ import annotations

import argparse

import numpy as np

from .plotting import plot_tracking
from .simulator import simulate


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quadrotor PID flight simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    hover = sub.add_parser("hover", help="hold a fixed altitude")
    hover.add_argument("--altitude", type=float, default=2.0)
    hover.add_argument("--duration", type=float, default=12.0)
    hover.add_argument("--plot", type=str, default=None, help="save a tracking plot")

    goto = sub.add_parser("goto", help="fly to a single waypoint")
    goto.add_argument("--x", type=float, default=1.0)
    goto.add_argument("--y", type=float, default=1.0)
    goto.add_argument("--z", type=float, default=2.0)
    goto.add_argument("--yaw", type=float, default=0.0, help="target yaw in degrees")
    goto.add_argument("--duration", type=float, default=20.0)
    goto.add_argument("--plot", type=str, default=None, help="save a tracking plot")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "hover":
        target = np.array([0.0, 0.0, args.altitude, 0.0])
    else:
        target = np.array([args.x, args.y, args.z, np.deg2rad(args.yaw)])

    result = simulate(reference=lambda t: target, duration=args.duration)
    final = result.position[-1]
    error = np.linalg.norm(final - target[:3])
    print(f"Final position: x={final[0]:.3f} y={final[1]:.3f} z={final[2]:.3f}")
    print(f"Position error: {error:.3f} m")

    if getattr(args, "plot", None):
        plot_tracking(result, path=args.plot)
        print(f"Saved plot to {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
