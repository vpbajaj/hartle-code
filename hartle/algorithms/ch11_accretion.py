"""Section 11.2 - accretion-disk efficiency around a compact object.

Gas spiralling inward through circular orbits can only fall as far as the
innermost stable circular orbit (ISCO, r = 6M for Schwarzschild); from there it
plunges. The energy it radiates on the way in is the binding energy of the ISCO,

    eta = 1 - e(r_ISCO),     e(r) = (1 - 2M/r) / sqrt(1 - 3M/r),

where e(r) is the energy per unit rest mass of a circular orbit. For Schwarzschild
e(6M) = sqrt(8/9), so eta ~= 0.057 -- about 8x more efficient than hydrogen
fusion (0.7%). A maximally spinning Kerr hole reaches ~42% (Sec 15).

Run ``python -m hartle.algorithms.ch11_accretion`` for the numbers.
"""

import numpy as np

from .schwarzschild_orbits import isco_radius


def circular_orbit_energy(r, M=1.0):
    """Energy per unit rest mass of a circular orbit at radius r (Schwarzschild):
        e(r) = (1 - 2M/r) / sqrt(1 - 3M/r).
    Defined for r > 3M; minimal (most bound) at the ISCO, r = 6M; -> 1 as r -> inf."""
    return (1.0 - 2.0 * M / r) / np.sqrt(1.0 - 3.0 * M / r)


def accretion_efficiency(M=1.0):
    """Fraction of rest-mass energy radiated spiralling from rest at infinity to
    the ISCO:  eta = 1 - e(r_ISCO) = 1 - sqrt(8/9) ~= 0.057 for Schwarzschild."""
    return 1.0 - circular_orbit_energy(isco_radius(M), M)


def _example():
    eta = accretion_efficiency(1.0)
    print("-" * 56)
    print(" Accretion-disk efficiency (Sec 11.2)\n")
    print(f"   ISCO radius                 = {isco_radius(1.0):.0f} M")
    print(f"   energy at ISCO  e(6M)       = {circular_orbit_energy(6.0):.4f}  (= sqrt(8/9))")
    print(f"   Schwarzschild efficiency    = {eta*100:.1f} %")
    print(f"   (hydrogen fusion ~ 0.7 %; maximal Kerr ~ 42 %)")
    print("-" * 56)


if __name__ == "__main__":
    _example()
