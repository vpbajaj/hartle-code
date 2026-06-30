"""Section 14 - 'a little rotation': geodetic precession and frame dragging.

Carry a gyroscope around a massive body and its spin axis slowly turns, by two
distinct effects:

* Geodetic (de Sitter) precession - present even for a NON-rotating mass. The
  spin is parallel-transported around the orbit, and in curved space a vector
  transported around a closed loop comes back rotated (the same holonomy as on
  the 2-sphere in hartle_07x_spacetime). The rate is
      Omega_geo = (3/2)(G M / c^2 r) * omega_orb,   omega_orb = sqrt(G M / r^3),
  i.e. 3 pi G M / (c^2 r) per orbit. For Gravity Probe B this is ~6.6 arcsec/yr.

* Frame dragging (Lense-Thirring) - present only if the body SPINS (angular
  momentum J). A spinning mass drags spacetime around with it; the slowly-
  rotating metric gains an off-diagonal g_t,phi, and local inertial frames are
  dragged at angular velocity
      omega_drag(r) = 2 G J / (c^2 r^3).
  The resulting gyro precession is much smaller (~39 mas/yr for Gravity Probe B).

Run ``python -m hartle.algorithms.ch14_geodetic`` for the Gravity Probe B numbers.
"""

import numpy as np

# SI constants and Earth / orbit data (Gravity Probe B).
G = 6.674e-11
C = 2.99792458e8
M_EARTH = 5.972e24                       # kg
R_EARTH = 6.371e6                        # m
OMEGA_EARTH = 7.2921e-5                  # rad/s (Earth's spin)
I_EARTH = 0.3307 * M_EARTH * R_EARTH**2  # moment of inertia
J_EARTH = I_EARTH * OMEGA_EARTH          # spin angular momentum (~5.85e33 kg m^2/s)
R_ORBIT_GPB = 7.027e6                    # m (polar orbit, ~656 km altitude)
YEAR = 3.155815e7                        # s
ARCSEC = 206264.806                      # arcsec per radian


def geodetic_rate(r, M):
    """Geodetic (de Sitter) precession rate (rad/s) for a gyro on a circular orbit:
        Omega = (3/2)(G M / c^2 r) * sqrt(G M / r^3)."""
    omega_orb = np.sqrt(G * M / r**3)
    return 1.5 * (G * M / (C**2 * r)) * omega_orb


def geodetic_per_orbit(r, M):
    """Geodetic precession per orbit (rad): 3 pi G M / (c^2 r)."""
    return 3.0 * np.pi * G * M / (C**2 * r)


def frame_dragging_omega(r, J):
    """Angular velocity (rad/s) at which local inertial frames are dragged at
    radius r by a body of spin J:  omega_drag = 2 G J / (c^2 r^3)."""
    return 2.0 * G * J / (C**2 * r**3)


def arcsec_per_year(rate_rad_per_s):
    """Convert a precession rate in rad/s to arcsec/yr."""
    return rate_rad_per_s * YEAR * ARCSEC


def _example():
    geo = arcsec_per_year(geodetic_rate(R_ORBIT_GPB, M_EARTH))
    drag = arcsec_per_year(frame_dragging_omega(R_ORBIT_GPB, J_EARTH))
    print("-" * 60)
    print(" Gravity Probe B: gyroscope precession in Earth orbit (Sec 14)\n")
    print(f" geodetic precession        = {geo*1000:.0f} mas/yr   (GR predicts 6606; measured 6602 +/- 18)")
    print(f" frame-dragging rate at r   = {drag*1000:.0f} mas/yr   (local frame-drag scale)")
    print(f"   gyro frame-drag signal   ~ 39 mas/yr   (GR predicts 39.2; measured 37 +/- 7)")
    print(f" ratio geodetic / frame-drag ~ {geo/0.0392:.0f}")
    print("-" * 60)


if __name__ == "__main__":
    _example()
