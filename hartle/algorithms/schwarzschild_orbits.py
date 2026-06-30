"""Schwarzschild orbital mechanics — the canonical effective potential (Hartle
§9.3). This is a **primitive** (like ``curtis/algorithms/stumpff``): the
``ch09_*`` result modules import these functions rather than redefining them.

Geometrized units G = c = 1; ``ell`` and ``e`` are the conserved angular
momentum and energy *per unit rest mass* (Hartle Eqs. 9.21–9.22), and the
orbit is taken in the equatorial plane.
"""

import numpy as np


def effective_potential(r, ell, M=1.0):
    """Effective potential for timelike Schwarzschild orbits (Hartle Eq. 9.28):

        V_eff(r) = -M/r + ell**2 / (2 r**2) - M ell**2 / r**3.

    The first two terms are the Newtonian central-force potential; the
    ``-M ell**2 / r**3`` term is the general-relativistic correction that turns
    the centrifugal barrier into one of finite height and drives perihelion
    precession.
    """
    return -M / r + ell**2 / (2.0 * r**2) - M * ell**2 / r**3


def isco_radius(M=1.0):
    """Innermost stable circular orbit, ``r_isco = 6 M`` (closed form).

    The circular-orbit radii are ``r_+/- = (ell^2/2M)[1 ± sqrt(1 - 12 (M/ell)^2)]``
    (Hartle Eq. 9.34). Stable and unstable orbits merge — the *innermost stable*
    orbit — when the discriminant vanishes at ``ell = sqrt(12) M``, giving the
    double root ``r = ell^2/(2M) = 6 M`` exactly.
    """
    return 6.0 * M


def photon_sphere(M=1.0):
    """Radius of the (unstable) circular photon orbit, ``r = 3 M`` (Hartle §9.4)."""
    return 3.0 * M


def circular_orbit_radii(ell, M=1.0):
    """The two circular-orbit radii of ``V_eff`` (Hartle Eq. 9.34), returned as
    ``(r_outer, r_inner)``:

    * ``r_outer = (ell^2/2M)(1 + sqrt(1 - 12 (M/ell)^2))`` - the larger root, a
      **stable** orbit at the minimum of ``V_eff``;
    * ``r_inner = (ell^2/2M)(1 - sqrt(...))`` - the smaller root, an
      **unstable** orbit at the maximum.

    Returns ``None`` when ``ell < sqrt(12) M`` and no circular orbits exist; at
    ``ell = sqrt(12) M`` the two merge into the ISCO at ``6 M``.
    """
    disc = 1.0 - 12.0 * (M / ell) ** 2
    if disc < -1e-12:                 # genuinely below sqrt(12) M: no circular orbits
        return None
    root = np.sqrt(max(disc, 0.0))    # clamp the float boundary: ell = sqrt(12) M is the ISCO
    pref = ell**2 / (2.0 * M)
    return pref * (1.0 + root), pref * (1.0 - root)
