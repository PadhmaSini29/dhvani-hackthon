#!/usr/bin/env python3
"""
Bee Trajectory Simulation (Lorenz-like system)

This program simulates a moving point (a "bee") in 3D space following
a dynamical system defined by:

    x' = a * (y - b)
    y' = b * x - y - x * z
    z' = x * y - c * z

You can also use the *classic Lorenz* version (use --classic flag):

    x' = a * (y - x)
    y' = b * x - y - x * z
    z' = x * y - c * z

Outputs:
    - data/bee_trajectory.csv
    - outputs/bee_trajectory.png
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


# -------------------------------
# Differential Equations
# -------------------------------
def deriv(t, state, a, b, c, classic=False):
    x, y, z = state
    if classic:
        dx = a * (y - x)      # Classic Lorenz version
    else:
        dx = a * (y - b)      # As given in your question
    dy = b * x - y - x * z
    dz = x * y - c * z
    return np.array([dx, dy, dz], dtype=float)


# -------------------------------
# Runge–Kutta 4th Order Integrator
# -------------------------------
def rk4(f, y0, t0, t1, dt, *fargs, **fkwargs):
    n = int(np.ceil((t1 - t0) / dt))
    t = np.linspace(t0, t1, n + 1)
    y = np.empty((n + 1, len(y0)), dtype=float)
    y[0] = y0
    for i in range(n):
        ti = t[i]
        yi = y[i]
        k1 = f(ti, yi, *fargs, **fkwargs)
        k2 = f(ti + dt / 2.0, yi + dt * k1 / 2.0, *fargs, **fkwargs)
        k3 = f(ti + dt / 2.0, yi + dt * k2 / 2.0, *fargs, **fkwargs)
        k4 = f(ti + dt, yi + dt * k3, *fargs, **fkwargs)
        y[i + 1] = yi + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


# -------------------------------
# Main Function
# -------------------------------
def main():
    parser = argparse.ArgumentParser(description="3D Bee Trajectory Simulator")
    parser.add_argument("--classic", action="store_true",
                        help="Use classic Lorenz equation x' = a*(y - x)")
    parser.add_argument("--dt", type=float, default=0.01,
                        help="Timestep (default: 0.01)")
    parser.add_argument("--tmax", type=float, default=40.0,
                        help="Total time (default: 40)")
    parser.add_argument("--a", type=float, default=10.0,
                        help="Parameter a (default: 10)")
    parser.add_argument("--b", type=float, default=28.0,
                        help="Parameter b (default: 28)")
    parser.add_argument("--c", type=float, default=2.667,
                        help="Parameter c (default: 2.667)")
    parser.add_argument("--x0", type=float, default=0.0,
                        help="Initial x (default: 0.0)")
    parser.add_argument("--y0", type=float, default=1.0,
                        help="Initial y (default: 1.0)")
    parser.add_argument("--z0", type=float, default=1.05,
                        help="Initial z (default: 1.05)")
    args = parser.parse_args()

    # Ensure output folders exist
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Initial conditions
    y0 = np.array([args.x0, args.y0, args.z0], dtype=float)

    # Integrate the system
    print("Running simulation...")
    t, Y = rk4(deriv, y0, 0.0, args.tmax, args.dt,
               args.a, args.b, args.c, classic=args.classic)
    x, y, z = Y.T

    # Save CSV
    csv_path = os.path.join("data", "bee_trajectory.csv")
    np.savetxt(csv_path, np.column_stack([t, x, y, z]),
               delimiter=",", header="t,x,y,z", comments="")
    print(f"Saved data → {csv_path}")

    # Plot trajectory
    fig = plt.figure(figsize=(8, 6), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x, y, z, linewidth=1.0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    title = "Bee Path (x' = a*(y - b))" if not args.classic else "Bee Path (classic x' = a*(y - x))"
    ax.set_title(title)
    plt.tight_layout()

    # Save plot
    png_path = os.path.join("outputs", "bee_trajectory.png")
    plt.savefig(png_path, bbox_inches="tight")
    print(f"Saved plot → {png_path}")

    # Optionally show plot if running interactively
    try:
        import sys
        if sys.stdout.isatty():
            plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()
