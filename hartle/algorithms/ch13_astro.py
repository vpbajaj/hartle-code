"""Section 13 - astrophysical black holes: weighing them, and Hawking radiation.

We never see a black hole directly; we infer a dark, compact mass from the orbits
of things around it, and call it a black hole when that mass exceeds anything else
it could be (a neutron star tops out near ~3 M_sun, Sec 24).

* Weighing by Kepler's third law: a body on a Keplerian orbit of semimajor axis a
  and period P about a dominant mass M gives  M = 4 pi^2 a^3 / (G P^2).  Applied to
  the star S2 orbiting the Galactic centre, this yields ~4e6 M_sun -- Sgr A*.

* Binary mass function:  f = P K^3 / (2 pi G)  (from the visible star's period P and
  radial-velocity amplitude K) is a firm *lower bound* on the unseen companion's mass.

* Hawking radiation: a black hole is not perfectly black. It glows at the Hawking
  temperature  T = hbar c^3 / (8 pi G M k_B)  (note T ~ 1/M: bigger holes are colder)
  and slowly evaporates, with lifetime  t = 5120 pi G^2 M^3 / (hbar c^4)  (~ M^3).

Run ``python -m hartle.algorithms.ch13_astro`` for the worked numbers.
"""

import numpy as np

# SI constants (this notebook deals in real-world units, not geometrized ones).
G = 6.674e-11          # m^3 kg^-1 s^-2
C = 2.99792458e8       # m/s
HBAR = 1.054571e-34    # J s
KB = 1.380649e-23      # J/K
M_SUN = 1.98892e30     # kg
AU = 1.495978707e11    # m
YEAR = 3.155815e7      # s
T_CMB = 2.725          # K


def mass_from_kepler(a, P):
    """Dominant central mass (kg) from a Keplerian orbit: M = 4 pi^2 a^3 / (G P^2).
    a in metres, P in seconds."""
    return 4.0 * np.pi**2 * a**3 / (G * P**2)


def mass_function(P, K):
    """Binary mass function (kg): f = P K^3 / (2 pi G). A lower bound on the unseen
    companion's mass, from the visible star's period P (s) and radial-velocity
    semi-amplitude K (m/s)."""
    return P * K**3 / (2.0 * np.pi * G)


def hawking_temperature(M):
    """Hawking temperature (K) of a black hole of mass M (kg):
        T = hbar c^3 / (8 pi G M k_B)."""
    return HBAR * C**3 / (8.0 * np.pi * G * M * KB)


def evaporation_time(M):
    """Black-hole evaporation lifetime (s): t = 5120 pi G^2 M^3 / (hbar c^4)."""
    return 5120.0 * np.pi * G**2 * M**3 / (HBAR * C**4)


def _example():
    a, P = 1020 * AU, 16.05 * YEAR                  # the star S2 at the Galactic centre
    M_sgrA = mass_from_kepler(a, P)
    print("-" * 60)
    print(" Astrophysical black holes (Sec 13)\n")
    print(f" Sgr A* from S2's orbit (a~1020 AU, P=16.05 yr):")
    print(f"   M = {M_sgrA:.2e} kg = {M_sgrA/M_SUN:.2e} M_sun   (a few million suns)")
    print()
    print(f" Hawking temperature, 1 M_sun hole : {hawking_temperature(M_SUN):.2e} K")
    print(f"   (vs the CMB at {T_CMB} K -> it absorbs more than it emits today)")
    print(f" Evaporation time, 1 M_sun hole    : {evaporation_time(M_SUN)/YEAR:.1e} yr")
    M_now = (13.8e9 * YEAR * HBAR * C**4 / (5120 * np.pi * G**2))**(1 / 3)
    print(f" A hole evaporating in ~13.8 Gyr   : M = {M_now:.1e} kg  (a primordial mountain-mass hole)")
    print("-" * 60)


if __name__ == "__main__":
    _example()
