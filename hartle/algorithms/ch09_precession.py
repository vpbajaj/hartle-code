"""Section 9.3 / 10.4 - the precession of the perihelion in Schwarzschild geometry.

A bound orbit in Schwarzschild does not close: its perihelion advances by a small
angle each lap. To leading order the advance per orbit is

    Delta phi = 6 pi M / [a (1 - e^2)]        (Hartle Sec 10.4)

with a the semimajor axis and e the eccentricity. Applied to Mercury this is the
famous ~43 arcsec/century anomaly that Newtonian gravity could not explain.

We get the orbit shape from the relativistic orbit ("Binet") equation
    d^2 u / d phi^2 + u = M / l^2 + 3 M u^2,    u = 1/r,
whose final 3 M u^2 term -- the general-relativistic correction -- is what makes
the ellipse turn.

Run ``python -m hartle.algorithms.ch09_precession`` to print the Mercury result.
"""

import numpy as np
from scipy.integrate import solve_ivp


def orbit_rhs(phi, y, M, l2):
    """Right-hand side of u'' + u = M/l^2 + 3 M u^2, as a first-order system."""
    u, u_prime = y
    return [u_prime, M / l2 + 3.0 * M * u**2 - u]


def integrate_orbit(p, e, M=1.0, n_orbits=6, n=40000):
    """Integrate the orbit equation from perihelion.

    p : semilatus rectum (= l^2 / M);  e : eccentricity;  M : mass (geometrized).
    Returns ``(phi, r)`` with ``r = 1/u`` sampled over ``n_orbits`` revolutions.
    """
    l2 = p * M
    u0 = (1.0 + e) / p                      # u is maximal (r minimal) at perihelion
    phi = np.linspace(0.0, n_orbits * 2 * np.pi, n)
    sol = solve_ivp(orbit_rhs, [phi[0], phi[-1]], [u0, 0.0], t_eval=phi,
                    args=(M, l2), rtol=1e-10, atol=1e-12)
    return phi, 1.0 / sol.y[0]


def measure_precession(phi, r):
    """Mean perihelion advance per orbit (radians), measured from a solution.

    Perihelia are the maxima of ``u = 1/r``; the advance is their mean angular
    spacing minus ``2 pi``.
    """
    u = 1.0 / r
    du = np.gradient(u, phi)
    s = np.sign(du)
    maxima = np.where((s[:-1] > 0) & (s[1:] <= 0))[0]
    peri = []
    for i in maxima:
        if 1 <= i < len(phi) - 1:                       # parabolic refinement of each peak
            x0, x1, x2 = phi[i - 1], phi[i], phi[i + 1]
            y0, y1, y2 = u[i - 1], u[i], u[i + 1]
            denom = 4 * y1 - 2 * y0 - 2 * y2
            xv = x1 - 0.5 * (x2 - x0) * (y2 - y0) / denom if denom != 0 else x1
            peri.append(xv)
    return float(np.diff(np.array(peri)).mean() - 2 * np.pi)


def precession_per_orbit(a, e, M):
    """Leading-order perihelion advance per orbit (radians), Hartle Sec 10.4:
        Delta phi = 6 pi M / [a (1 - e^2)].
    """
    return 6.0 * np.pi * M / (a * (1.0 - e**2))


def precession_arcsec_per_century(a, e, M, period_days):
    """The observable: perihelion advance in arcseconds per century."""
    rad_per_orbit = precession_per_orbit(a, e, M)
    orbits_per_century = 100.0 * 365.25 / period_days
    return np.degrees(rad_per_orbit) * 3600.0 * orbits_per_century


def _example_mercury():
    """Reproduce the GR contribution to Mercury's perihelion advance."""
    M_sun_km = 1.476625                      # G M_sun / c^2 in km
    a, e, period = 5.7909e7, 0.205630, 87.9691   # Mercury: a (km), e, period (days)
    val = precession_arcsec_per_century(a, e, M_sun_km, period)
    print("-" * 52)
    print(" Mercury perihelion precession (Sec 9.3 / 10.4)\n")
    print(f" Semimajor axis a (km)   = {a:.4e}")
    print(f" Eccentricity e          = {e}")
    print(f" Orbital period (days)   = {period}")
    print(f" GR precession           = {val:.2f} arcsec/century")
    print(f" (observed anomaly       ~ 43 arcsec/century)")
    print("-" * 52)


if __name__ == "__main__":
    _example_mercury()
