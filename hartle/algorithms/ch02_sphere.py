"""§2 / §8 - geodesics on the 2-sphere (great circles) and the wormhole
travel-time example (Hartle Example 8.5).

The 2-sphere is the simplest curved space, and its geodesics are great circles -
the cleanest validation that the symbolic core + integrator actually solve the
geodesic equation. We also reproduce Hartle's Example 8.5: a traveler falling
radially through a wormhole at four-velocity ``U`` crosses from ``r = R`` to
``r = -R`` in proper time ``Delta tau = 2 R / U``.

Run ``python -m hartle.algorithms.ch02_sphere`` for the worked examples.
"""

import numpy as np

from .geodesics import integrate, norm_along
from .metrics import sphere2, wormhole


def great_circle(theta0, phi0, u_theta0, u_phi0, lam_max=2 * np.pi, n_eval=400):
    """Integrate a geodesic on the unit 2-sphere from the given initial data.

    Returns ``(spacetime, solution)``; the path traces a great circle.
    """
    st = sphere2()
    sol = integrate(st, [theta0, phi0], [u_theta0, u_phi0],
                    (0.0, lam_max), param_values={"a": 1.0}, n_eval=n_eval)
    return st, sol


def wormhole_traveltime(R, U):
    """Proper time to cross the wormhole from ``r=R`` to ``r=-R`` (Eq. analytic
    result of Example 8.5): ``Delta tau = 2 R / U``."""
    return 2.0 * R / U


def _example_great_circle():
    st, sol = great_circle(np.pi / 3, 0.0, 0.25, 0.9, lam_max=6.0, n_eval=400)
    drift = np.ptp(norm_along(st, sol.y, param_values={"a": 1.0}))
    print("-" * 56)
    print(" §2/§8 - a geodesic on the unit 2-sphere is a great circle\n")
    print(f"   start (theta, phi) = ({np.pi/3:.4f}, 0.0),  u = (0.25, 0.9)")
    print(f"   |u.u| drift over the path = {drift:.2e}  (conserved -> ~0)")
    print("-" * 56)


def _example_8_5():
    R, U = 10.0, 0.5
    st = wormhole()
    u_t = np.sqrt(1.0 + U**2)                      # u.u = -1, radial infall
    sol = integrate(st, [0.0, R, np.pi / 2, 0.0], [u_t, -U, 0.0, 0.0],
                    (0.0, wormhole_traveltime(R, U)),
                    param_values={"b": 1.0}, n_eval=200)
    print(" Example 8.5 - travel time through a wormhole\n")
    print(f"   throat b = 1,  start r = {R},  radial 4-velocity U = {U}")
    print(f"   analytic   Delta tau = 2R/U = {wormhole_traveltime(R, U):g}")
    print(f"   integrated r(Delta tau)     = {sol.y[1, -1]:.4f}   (expect {-R})")
    print("-" * 56)


if __name__ == "__main__":
    _example_great_circle()
    _example_8_5()
