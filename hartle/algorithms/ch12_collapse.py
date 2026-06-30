"""Section 12.2 - Oppenheimer-Snyder gravitational collapse.

The simplest model of a black hole forming: a uniform ball of pressureless dust,
initially at rest with surface radius R0, collapsing under its own gravity. By
Birkhoff's theorem the exterior is Schwarzschild, so the star's *surface* falls on
a radial timelike geodesic - free-fall from rest at R0. Its proper-time history is
the familiar cycloid

    r(eta) = (R0/2)(1 + cos eta),    tau(eta) = sqrt(R0^3/8M) (eta + sin eta),

reaching r = 0 in the finite proper time

    tau_collapse = (pi/2) sqrt(R0^3 / 2M).

But a distant observer (Schwarzschild t) never sees the surface cross r = 2M: the
coordinate time diverges and the light from the surface redshifts to black. That
is how a horizon forms - smoothly for the star, asymptotically for the watcher.

Run ``python -m hartle.algorithms.ch12_collapse`` for the worked numbers.
"""

import numpy as np
from scipy.integrate import solve_ivp


def surface_trajectory(R0, M=1.0, n=400):
    """Proper-time history of the collapsing surface (the cycloid).
    Returns ``(tau, r)`` from r = R0 (tau = 0) down to r = 0."""
    eta = np.linspace(0.0, np.pi, n)
    r = (R0 / 2.0) * (1.0 + np.cos(eta))
    tau = np.sqrt(R0**3 / (8.0 * M)) * (eta + np.sin(eta))
    return tau, r


def collapse_time_to_singularity(R0, M=1.0):
    """Proper time for the surface to collapse from rest at R0 to r = 0:
        tau = (pi/2) sqrt(R0^3 / 2M)."""
    return (np.pi / 2.0) * np.sqrt(R0**3 / (2.0 * M))


def surface_coordinate_time(R0, M=1.0, r_min=2.001, n=400):
    """Schwarzschild coordinate time of the surface vs radius, integrating
    dt/dr = -e / [(1 - 2M/r) sqrt(2M/r - 2M/R0)],  e = sqrt(1 - 2M/R0).
    Returns ``(r, t)``; t diverges as r -> 2M (the surface appears to freeze)."""
    e = np.sqrt(1.0 - 2.0 * M / R0)

    def dt_dr(r, t):
        return -e / ((1.0 - 2.0 * M / r) * np.sqrt(max(2.0 * M / r - 2.0 * M / R0, 1e-300)))

    r_start = R0 * (1.0 - 1e-6)                     # step just inside R0 (dt/dr is singular at R0)
    r_eval = np.linspace(r_start, r_min, n)
    sol = solve_ivp(dt_dr, [r_start, r_min], [0.0], t_eval=r_eval, rtol=1e-9, atol=1e-12)
    return sol.t, sol.y[0]


def redshift_factor(r, M=1.0):
    """Gravitational redshift of light from the surface at radius r:
        1 / sqrt(1 - 2M/r).  Diverges as r -> 2M (the star fades to black)."""
    return 1.0 / np.sqrt(1.0 - 2.0 * M / r)


def _example():
    R0, M = 10.0, 1.0
    tau, r = surface_trajectory(R0, M)
    print("-" * 56)
    print(" Oppenheimer-Snyder collapse of a dust star (Sec 12.2)\n")
    print(f" initial surface radius R0          = {R0} M")
    print(f" proper time to reach r = 0         = {collapse_time_to_singularity(R0, M):.2f} M  (finite)")
    print(f"   (cycloid endpoint tau[-1]        = {tau[-1]:.2f} M)")
    print(f" redshift of surface light at r=2.01M = {redshift_factor(2.01, M):.1f}")
    print(f" redshift at r=2.0001 M               = {redshift_factor(2.0001, M):.0f}  (-> infinity: fades to black)")
    print("-" * 56)


if __name__ == "__main__":
    _example()
