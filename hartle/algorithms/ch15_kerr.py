"""Section 15 - the Kerr (rotating) black hole.

A spinning black hole is described by the Kerr metric, with a single extra
parameter a = J/M (spin angular momentum per unit mass), bounded by 0 <= a <= M.
Rotation reshapes everything:

* Two horizons, r_pm = M +/- sqrt(M^2 - a^2). The outer one r_+ is the event
  horizon; they merge at a = M (extremal). For a > M there is no horizon at all -
  a naked singularity, which cosmic censorship conjectures nature forbids.

* The ergosphere, bounded by the static limit r_E(theta) = M + sqrt(M^2 - a^2 cos^2 theta).
  It equals 2M at the equator and touches the horizon at the poles. Between r_+ and
  r_E frame dragging is so strong that *no observer can remain static* - everything
  must rotate with the hole - yet one can still escape (it is outside the horizon).
  Negative-energy orbits there allow the Penrose process: extracting the hole's
  rotational energy.

* A spin-dependent ISCO (Bardeen-Press-Teukolsky): the prograde innermost stable
  orbit shrinks from 6M (a=0) to M (extremal), the retrograde one grows to 9M. The
  deeper prograde ISCO raises the accretion efficiency from 5.7% to ~42%.

Run ``python -m hartle.algorithms.ch15_kerr`` for the worked numbers.
"""

import numpy as np


def kerr_horizons(a, M=1.0):
    """Inner and outer horizon radii r_pm = M +/- sqrt(M^2 - a^2).
    Returns ``(r_plus, r_minus)``, or ``None`` if a > M (no horizon: a naked
    singularity, forbidden by cosmic censorship)."""
    disc = M**2 - a**2
    if disc < 0:
        return None
    s = np.sqrt(disc)
    return M + s, M - s


def ergosphere_radius(theta, a, M=1.0):
    """Outer boundary of the ergosphere (the static limit):
        r_E(theta) = M + sqrt(M^2 - a^2 cos^2 theta).
    Equals 2M at the equator (theta=pi/2) and r_+ at the poles (theta=0)."""
    return M + np.sqrt(M**2 - a**2 * np.cos(theta)**2)


def isco_radius(a, M=1.0, prograde=True):
    """Innermost stable circular orbit of Kerr (Bardeen-Press-Teukolsky):
        r/M = 3 + Z2 -/+ sqrt((3 - Z1)(3 + Z1 + 2 Z2)),
    minus for prograde, plus for retrograde. a=0 -> 6M; extremal prograde -> M;
    extremal retrograde -> 9M."""
    chi = a / M
    Z1 = 1.0 + (1.0 - chi**2)**(1.0 / 3.0) * ((1.0 + chi)**(1.0 / 3.0) + (1.0 - chi)**(1.0 / 3.0))
    Z2 = np.sqrt(3.0 * chi**2 + Z1**2)
    sign = -1.0 if prograde else 1.0
    return M * (3.0 + Z2 + sign * np.sqrt((3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2)))


def _example():
    M = 1.0
    print("-" * 60)
    print(" The Kerr rotating black hole (Sec 15)\n")
    for a in [0.0, 0.5, 0.9, 1.0]:
        rp, rm = kerr_horizons(a, M)
        print(f" a = {a:.1f} M:  horizons r_+ = {rp:.3f} M, r_- = {rm:.3f} M;  "
              f"ISCO prograde = {isco_radius(a, M, True):.3f} M, retrograde = {isco_radius(a, M, False):.3f} M")
    print(f"\n ergosphere at a=0.9M:  equator r_E = {ergosphere_radius(np.pi/2, 0.9):.2f} M, "
          f"pole r_E = {ergosphere_radius(0.0, 0.9):.3f} M (= r_+)")
    print(f" a > M would give no horizon (naked singularity): kerr_horizons(1.1) = {kerr_horizons(1.1)}")
    print("-" * 60)


if __name__ == "__main__":
    _example()
