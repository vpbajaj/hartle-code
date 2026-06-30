"""Section 11.1 - gravitational lensing by a point mass.

The same bending angle 4M/b from Sec 9.4, applied to a background source behind a
foreground mass, produces multiple images, magnification, and -- for perfect
alignment -- an Einstein ring. For a point lens the geometry reduces to the
lens equation

    beta = theta - theta_E^2 / theta,

where beta is the (unobservable) true source angle, theta an image angle, and

    theta_E = sqrt( 4 M D_LS / (D_L D_S) )

is the Einstein ring radius (D_L, D_S, D_LS: observer-lens, observer-source,
lens-source distances). Solving the quadratic gives two images on opposite sides
of the lens; as beta -> 0 they merge into a ring of radius theta_E.

Run ``python -m hartle.algorithms.ch11_lensing`` for a galaxy-lens example.
"""

import numpy as np


def einstein_radius(M, D_L, D_S, D_LS):
    """Einstein ring angular radius (radians): theta_E = sqrt(4 M D_LS / (D_L D_S))."""
    return np.sqrt(4.0 * M * D_LS / (D_L * D_S))


def image_positions(beta, theta_E):
    """The two image angles for a source at true angle ``beta`` behind a point
    lens, from beta = theta - theta_E^2/theta:
        theta_pm = ( beta +/- sqrt(beta^2 + 4 theta_E^2) ) / 2.
    Returns ``(theta_plus, theta_minus)`` (outer image, inner image)."""
    root = np.sqrt(beta**2 + 4.0 * theta_E**2)
    return 0.5 * (beta + root), 0.5 * (beta - root)


def magnification(beta, theta_E):
    """Total point-lens magnification: mu = (u^2 + 2) / (u sqrt(u^2 + 4)),
    with u = |beta| / theta_E. Diverges as u -> 0 (the ring)."""
    u = np.abs(beta) / theta_E
    return np.inf if u == 0 else (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))


def _example():
    # A galaxy lens (10^11 M_sun) halfway to a source 1 Gpc away.
    M_sun_km = 1.476625
    Gpc_km = 3.0857e22
    M = 1.0e11 * M_sun_km
    D_S, D_L, D_LS = 1.0 * Gpc_km, 0.5 * Gpc_km, 0.5 * Gpc_km
    th_E = einstein_radius(M, D_L, D_S, D_LS)
    print("-" * 56)
    print(" Gravitational lensing by a 1e11 M_sun galaxy (Sec 11.1)\n")
    print(f"   Einstein radius theta_E = {np.degrees(th_E)*3600:.3f} arcsec")
    beta = 0.4 * th_E
    tp, tm = image_positions(beta, th_E)
    print(f"   source at beta = 0.4 theta_E  ->  images at "
          f"{tp/th_E:+.3f} and {tm/th_E:+.3f}  (units of theta_E)")
    print(f"   total magnification = {magnification(beta, th_E):.2f}")
    print("-" * 56)


if __name__ == "__main__":
    _example()
