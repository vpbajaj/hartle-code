"""Section 9.4 - the bending of light (and the Shapiro time delay) in Schwarzschild.

Light follows null geodesics. For a ray of impact parameter b passing a mass M,
the orbit-shape equation loses the constant term that timelike orbits had:

    d^2 u / d phi^2 + u = 3 M u^2,      u = 1/r,

and the total bending of the ray works out, to leading order, to

    Delta phi = 4 M / b        (Hartle Sec 9.4).

For a ray grazing the Sun this is ~1.75 arcsec -- twice the value a Newtonian
"light corpuscle" would give, and the prediction Eddington confirmed in 1919.

Run ``python -m hartle.algorithms.ch09_light`` to print the solar deflection.
"""

import numpy as np
from scipy.integrate import solve_ivp


def null_orbit_rhs(phi, y, M):
    """Right-hand side of u'' + u = 3 M u^2 as a first-order system [u, u']."""
    u, u_prime = y
    return [u_prime, 3.0 * M * u**2 - u]


def integrate_null_orbit(b, M=1.0, n=4000):
    """Integrate a light ray from its incoming asymptote (u=0, u'=1/b) until it
    escapes (u returns to 0). Returns ``(phi, r)`` with ``r = 1/u``.
    """
    rhs = lambda phi, y: null_orbit_rhs(phi, y, M)
    escaped = lambda phi, y: y[0]
    escaped.terminal = True
    escaped.direction = -1                         # trigger when u descends back through 0
    sol = solve_ivp(rhs, [1e-9, np.pi + 1.5], [0.0, 1.0 / b], events=escaped,
                    rtol=1e-11, atol=1e-13, dense_output=True, max_step=1e-2)
    phi_end = sol.t_events[0][0]
    phi = np.linspace(1e-6, phi_end, n)
    return phi, 1.0 / sol.sol(phi)[0]


def measure_deflection(b, M=1.0):
    """Numerically integrated bending angle: (escape angle) - pi."""
    rhs = lambda phi, y: null_orbit_rhs(phi, y, M)
    escaped = lambda phi, y: y[0]
    escaped.terminal = True
    escaped.direction = -1
    sol = solve_ivp(rhs, [1e-9, np.pi + 1.5], [0.0, 1.0 / b], events=escaped,
                    rtol=1e-12, atol=1e-14, max_step=1e-3)
    return float(sol.t_events[0][0] - np.pi)


def deflection_angle(b, M):
    """Leading-order light deflection (Hartle Sec 9.4): Delta phi = 4 M / b."""
    return 4.0 * M / b


def deflection_arcsec(b, M):
    """Light deflection in arcseconds (b and M in the same length unit)."""
    return np.degrees(deflection_angle(b, M)) * 3600.0


def _example_sun():
    """Deflection of starlight grazing the limb of the Sun."""
    M_sun_km, R_sun_km = 1.476625, 696000.0      # G M_sun / c^2 (km), solar radius (km)
    val = deflection_arcsec(R_sun_km, M_sun_km)
    print("-" * 52)
    print(" Deflection of starlight grazing the Sun (Sec 9.4)\n")
    print(f" M_sun (geometrized) = {M_sun_km} km")
    print(f" impact parameter b  = R_sun = {R_sun_km} km")
    print(f" deflection 4M/b     = {val:.3f} arcsec")
    print(f" (Newtonian 2M/b     = {val/2:.3f}; Eddington 1919 measured ~1.75)")
    print("-" * 52)


if __name__ == "__main__":
    _example_sun()
