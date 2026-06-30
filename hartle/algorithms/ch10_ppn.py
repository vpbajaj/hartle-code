"""Section 10 - the parametrized post-Newtonian (PPN) framework and solar-system tests.

How do we know gravity is described by *general relativity* and not some other
metric theory? Write the weak-field metric with two free parameters,

    g_tt = -(1 - 2M/r + 2 beta (M/r)^2 + ...),   g_ij = (1 + 2 gamma M/r) delta_ij,

where gamma measures how much spatial curvature a mass produces and beta the
nonlinearity of gravity. General relativity is the single point gamma = beta = 1.
Each classic test measures a combination of them:

    light deflection      Delta phi = (1 + gamma)/2 * (4 M / b)
    perihelion precession Delta phi = (2 + 2 gamma - beta)/3 * 6 pi M / [a(1-e^2)]

so the Sec 9 results are just the gamma = beta = 1 case. Measuring gamma and beta
and finding them equal to 1 (to ~1e-5 today) is how GR is confirmed locally.

Run ``python -m hartle.algorithms.ch10_ppn`` for the GR predictions and the data.
"""

import numpy as np

from .ch09_light import deflection_angle as _gr_deflection          # GR (gamma=1): 4M/b
from .ch09_precession import precession_per_orbit as _gr_precession  # GR: 6 pi M / [a(1-e^2)]

# --- measured PPN parameters (value, 1-sigma) ---
GAMMA_CASSINI = (1.000021, 0.000023)   # Bertotti, Iess & Tortora, Nature 2003: gamma-1=(2.1+/-2.3)e-5
BETA_MEASURED = (1.0, 0.0001)          # |beta-1| <~ 1e-4 (lunar laser ranging / planetary ephemerides)


def ppn_light_deflection(b, M, gamma=1.0):
    """PPN light deflection: Delta phi = (1 + gamma)/2 * 4 M / b.
    gamma = 1 is GR (4M/b); gamma = 0 (no space curvature) halves it to 2M/b."""
    return (1.0 + gamma) / 2.0 * 4.0 * M / b


def ppn_perihelion_precession(a, e, M, gamma=1.0, beta=1.0):
    """PPN perihelion advance per orbit:
        Delta phi = (2 + 2 gamma - beta)/3 * 6 pi M / [a (1 - e^2)].
    gamma = beta = 1 is GR (the 6 pi M / p of Sec 9.3 / 10.4)."""
    return (2.0 + 2.0 * gamma - beta) / 3.0 * 6.0 * np.pi * M / (a * (1.0 - e**2))


def _example():
    M_sun_km, R_sun_km = 1.476625, 696000.0
    a, e, P = 5.7909e7, 0.205630, 87.9691
    print("-" * 56)
    print(" PPN tests of general relativity (Sec 10)\n")
    print(" GR is the point gamma = beta = 1.  At that point:")
    print(f"   light deflection (Sun)   = "
          f"{np.degrees(ppn_light_deflection(R_sun_km, M_sun_km, 1.0))*3600:.3f} arcsec")
    print(f"   Mercury precession        = "
          f"{np.degrees(ppn_perihelion_precession(a, e, M_sun_km, 1.0, 1.0))*3600*100*365.25/P:.2f} arcsec/century")
    print()
    print(f"   measured gamma = {GAMMA_CASSINI[0]:.6f} +/- {GAMMA_CASSINI[1]:.6f}   (Cassini 2003)")
    print(f"   measured beta  = {BETA_MEASURED[0]:.4f} +/- {BETA_MEASURED[1]:.4f}   (LLR / ephemerides)")
    print("   both consistent with the GR value 1 -> general relativity confirmed.")
    print("-" * 56)


if __name__ == "__main__":
    _example()
