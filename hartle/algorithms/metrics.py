"""A library of spacetime metrics (Hartle).

Each constructor is the **single source of truth** for its coordinate and
parameter symbols: it creates them once, with sensible assumptions, and hands
them to a :class:`~hartle.algorithms.spacetime.Spacetime`. Import the returned
object's ``.coords`` / ``.params`` rather than re-creating symbols elsewhere
(see ``spacetime.py`` for why).

All metrics use signature (-,+,+,+) and geometrized units G = c = 1.
"""

import sympy as sp

from .spacetime import Spacetime


def minkowski():
    """Flat spacetime in Cartesian coordinates."""
    t, x, y, z = sp.symbols("t x y z", real=True)
    g = sp.diag(-1, 1, 1, 1)
    return Spacetime((t, x, y, z), g, name="Minkowski")


def plane_polar():
    """The flat 2-plane in polar coordinates (Hartle Eq. 2.8, Example 8.1)."""
    r = sp.Symbol("r", positive=True)
    phi = sp.Symbol("phi", real=True)
    g = sp.diag(1, r**2)
    return Spacetime((r, phi), g, name="Plane (polar)")


def sphere2():
    """The 2-sphere of radius ``a`` (Hartle §2). Coordinates ``(theta, phi)``."""
    theta = sp.Symbol("theta", real=True)
    phi = sp.Symbol("phi", real=True)
    a = sp.Symbol("a", positive=True)
    g = sp.diag(a**2, a**2 * sp.sin(theta) ** 2)
    return Spacetime((theta, phi), g, params={"a": a}, name="2-sphere")


def schwarzschild():
    """Schwarzschild geometry outside a spherical mass ``M`` (Hartle Eq. 9.10)."""
    t = sp.Symbol("t", real=True)
    r = sp.Symbol("r", positive=True)
    theta = sp.Symbol("theta", real=True)
    phi = sp.Symbol("phi", real=True)
    M = sp.Symbol("M", positive=True)
    f = 1 - 2 * M / r
    g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(theta) ** 2)
    return Spacetime((t, r, theta, phi), g, params={"M": M}, name="Schwarzschild")


def wormhole():
    """The spherical wormhole geometry (Hartle Eq. 7.39, Examples 8.2 & 8.5).

    ``ds^2 = -dt^2 + dr^2 + (b^2 + r^2)(dtheta^2 + sin^2 theta dphi^2)``; ``r``
    runs over the whole real line, with the throat (radius ``b``) at ``r = 0``.
    """
    t = sp.Symbol("t", real=True)
    r = sp.Symbol("r", real=True)
    theta = sp.Symbol("theta", real=True)
    phi = sp.Symbol("phi", real=True)
    b = sp.Symbol("b", positive=True)
    rho2 = b**2 + r**2
    g = sp.diag(-1, 1, rho2, rho2 * sp.sin(theta) ** 2)
    return Spacetime((t, r, theta, phi), g, params={"b": b}, name="Wormhole")
