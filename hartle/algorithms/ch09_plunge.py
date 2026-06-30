"""Section 9.3 (radial plunge) and Example 9.1 (escape velocity) in Schwarzschild.

Drop a particle straight in (angular momentum l = 0). Released from rest at
infinity (e = 1), the radial equation is (dr/dtau)^2 = 2M/r, whose solution

    r(tau) = [(3/2) sqrt(2M) (tau_* - tau)]^(2/3)        (Hartle Eq 9.38)

reaches r = 0 in FINITE proper time, sailing straight across r = 2M. But the
Schwarzschild COORDINATE time for the same infall (Eq 9.40) diverges as
r -> 2M: a distant clock never sees the horizon crossed. Nothing is wrong with
spacetime there -- the curvature is finite (see hartle_09_schwarzschild) -- only
the coordinates fail. Horizon-penetrating coordinates fix it in Chapter 12.

Run ``python -m hartle.algorithms.ch09_plunge`` for the worked numbers.
"""

import numpy as np


def proper_time_to_center(r, M):
    """Proper time to fall from radius r to r = 0, released from rest at infinity
    (Eq 9.38):  tau(r) = (2/3) r^(3/2) / sqrt(2 M). Finite for every r."""
    return (2.0 / 3.0) * r**1.5 / np.sqrt(2.0 * M)


def coordinate_time(r, M):
    """Schwarzschild coordinate time along the infall (Eq 9.40, up to a constant):
        t(r) / 2M = -(2/3) x^3 - 2 x + ln|(x+1)/(x-1)|,    x = sqrt(r / 2M).
    The log term diverges as r -> 2M (x -> 1): the horizon crossing takes
    infinite coordinate time."""
    x = np.sqrt(r / (2.0 * M))
    return 2.0 * M * (-(2.0 / 3.0) * x**3 - 2.0 * x + np.log(np.abs((x + 1.0) / (x - 1.0))))


def escape_velocity(R, M):
    """Radial escape velocity measured by a static observer at radius R
    (Hartle Example 9.1):  V_escape = sqrt(2 M / R).
    Same form as Newtonian; -> 1 (the speed of light) as R -> 2M."""
    return np.sqrt(2.0 * M / R)


def _example():
    M = 1.0
    print("-" * 52)
    print(" Radial plunge and escape velocity (Sec 9.3 / Ex 9.1)\n")
    print(f" proper time to fall 10M -> center : {proper_time_to_center(10.0, M):.3f} M  (finite)")
    print(f" proper time to fall  2M -> center : {proper_time_to_center(2.0, M):.3f} M  (finite)")
    print(f" coordinate time at r = 2.001 M    : {coordinate_time(2.001, M):.2f} M")
    print(f" coordinate time at r = 2.000001 M : {coordinate_time(2.000001, M):.2f} M  (diverging)")
    print()
    print(f" escape velocity at R = 10 M : V = {escape_velocity(10.0, M):.4f} c")
    print(f" escape velocity at R =  2 M : V = {escape_velocity(2.0, M):.4f} c  (= light speed, the horizon)")
    print("-" * 52)


if __name__ == "__main__":
    _example()
