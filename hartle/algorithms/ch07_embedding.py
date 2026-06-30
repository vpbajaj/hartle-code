"""Section 7 - the spatial geometry of curved spacetime: proper distance and embedding.

Section 6 showed that gravity curves *time* - the rate of a clock is g_tt. Here is the
spatial half of the same story, encoded in g_rr. In Schwarzschild geometry (G = c = 1)

    ds^2 = -(1 - 2M/r) dt^2 + dr^2/(1 - 2M/r) + r^2 dOmega^2 ,

two facts about *space* (a t = const slice) are easy to miss and important to get right:

1. The radial coordinate r is the AREAL radius: the 2-sphere at r has proper area
   4*pi*r^2, so r is *defined by area*, not by distance to the centre.

2. The proper radial distance between two radii is NOT r2 - r1 but

       L = integral_{r1}^{r2} dr / sqrt(1 - 2M/r)  >  r2 - r1 ,

   because g_rr = 1/(1 - 2M/r) > 1: space is stretched radially near the mass.

The two facts together mean space is non-Euclidean: a circle of areal radius r has
circumference 2*pi*r yet the proper distance from its centre is *more* than r. You can
picture the whole geometry by embedding the equatorial slice as a surface in flat 3-space
- the **Flamm paraboloid**, z(r) = sqrt(8 M (r - 2M)), whose throat sits at r = 2M.

Run ``python -m hartle.algorithms.ch07_embedding`` for the worked examples.
"""

import numpy as np
from scipy.integrate import quad


def g_rr(r, M):
    """Radial metric coefficient g_rr = 1/(1 - 2M/r) of Schwarzschild (G = c = 1).
    Greater than 1 outside the horizon, so radial rulers are 'stretched'."""
    return 1.0 / (1.0 - 2.0 * M / r)


def proper_radial_distance(r1, r2, M):
    """Proper radial distance  integral_{r1}^{r2} dr / sqrt(1 - 2M/r)  between two radii
    outside the horizon (numeric). Exceeds the coordinate difference r2 - r1."""
    val, _ = quad(lambda r: 1.0 / np.sqrt(1.0 - 2.0 * M / r), r1, r2)
    return val


def proper_radial_distance_exact(r1, r2, M):
    """Closed form of the proper radial distance:
        F(r) = sqrt(r(r - 2M)) + M ln(r - M + sqrt(r(r - 2M))),   L = F(r2) - F(r1).
    Valid for r >= 2M; agrees with the numeric integral."""
    def F(r):
        s = np.sqrt(r * (r - 2.0 * M))
        return s + M * np.log(r - M + s)
    return F(r2) - F(r1)


def sphere_area(r):
    """Proper area of the 2-sphere at Schwarzschild radius r:  4*pi*r^2. This is what
    *defines* r (the areal radius) - it is not the distance from the centre."""
    return 4.0 * np.pi * r**2


def circumference(r):
    """Proper circumference of a circle of areal radius r in the equatorial slice: 2*pi*r.
    Yet the proper distance to its centre exceeds r - the hallmark of curved space."""
    return 2.0 * np.pi * r


def embedding_z(r, M):
    """Flamm paraboloid: the height z(r) of the embedded equatorial (t, theta = pi/2)
    slice of Schwarzschild in flat cylindrical 3-space,

        z(r) = sqrt(8 M (r - 2M)) .

    Revolving z(r) about the axis reproduces the true spatial geometry around a mass; the
    throat (narrowest circle) is at r = 2M, z = 0, and the surface flares *outward* from
    there (the honest picture - not the downward 'rubber sheet' cartoon)."""
    return np.sqrt(8.0 * M * (r - 2.0 * M))


def embedding_slope(r, M):
    """Slope dz/dr = sqrt(2M/(r - 2M)) of the Flamm paraboloid. It satisfies the defining
    relation 1 + (dz/dr)^2 = g_rr, and diverges at the throat r = 2M (vertical wall)."""
    return np.sqrt(2.0 * M / (r - 2.0 * M))


def _example():
    M = 1.0
    print("-" * 62)
    print(" Spatial geometry of Schwarzschild (Sec 7),  G = c = 1,  M = 1\n")

    L_num = proper_radial_distance(3.0, 10.0, M)
    L_exact = proper_radial_distance_exact(3.0, 10.0, M)
    print(f" proper radial distance from r=3M to r=10M:")
    print(f"   numeric  L = {L_num:.4f} M")
    print(f"   exact    L = {L_exact:.4f} M")
    print(f"   coordinate  r2 - r1 = {10.0 - 3.0:.4f} M   ->  excess {L_num - 7.0:.4f} M (space is stretched)\n")

    print(f" the 2-sphere at r=10M:")
    print(f"   proper area        = 4 pi r^2 = {sphere_area(10.0):.3f}   (so r=10M is the *areal* radius)")
    print(f"   circumference       = 2 pi r   = {circumference(10.0):.3f}")
    print(f"   but distance from the throat (r=2M) = {proper_radial_distance_exact(2.0, 10.0, M):.3f} M  >  10M - 2M\n")

    print(f" Flamm paraboloid  z(r) = sqrt(8 M (r - 2M)):")
    for r in (2.0, 3.0, 6.0, 10.0):
        print(f"   r = {r:4.1f} M :  z = {embedding_z(r, M):.4f} M")
    r = 5.0
    print(f"\n defining relation at r=5M:  1 + (dz/dr)^2 = {1 + embedding_slope(r, M)**2:.5f}"
          f"   g_rr = {g_rr(r, M):.5f}")
    print("-" * 62)


if __name__ == "__main__":
    _example()
