"""Examples 8.1-8.4 - geodesic equations and Christoffel symbols from a metric.

Hartle finds the Christoffels by writing down the geodesic Lagrangian and reading
them off (Examples 8.1-8.4). Here we get the same answers straight from the
metric via the symbolic core, and reproduce his hand results: the plane in polar
coordinates (Eq. 8.17) and the wormhole geometry (Eq. 8.18).

Run ``python -m hartle.algorithms.ch08_geodesics`` to print the worked examples.
"""

import sympy as sp

from .metrics import plane_polar, wormhole


def nonzero_christoffels(st):
    """Return ``{(a, b, c): Gamma^a_{bc}}`` for the nonzero symbols (``b <= c``)."""
    n = st.dim
    G = st.christoffel()
    out = {}
    for a in range(n):
        for b in range(n):
            for c in range(b, n):
                if G[a][b][c] != 0:
                    out[(a, b, c)] = G[a][b][c]
    return out


def _example_8_1_3():
    """Examples 8.1 & 8.3 - geodesics of the plane in polar coordinates."""
    st = plane_polar()
    G = st.christoffel()
    print("-" * 56)
    print(" Examples 8.1 & 8.3 - the plane in polar coordinates (r, phi)\n")
    print(f"   Gamma^r_phiphi = {G[0][1][1]}        (Hartle Eq. 8.17: -r)")
    print(f"   Gamma^phi_rphi = {G[1][0][1]}      (Hartle Eq. 8.17:  1/r)")
    print("-" * 56)


def _example_8_2_4():
    """Examples 8.2 & 8.4 - geodesics in the wormhole geometry (Eq. 8.18)."""
    st = wormhole()
    G = st.christoffel()
    # index order: 0=t, 1=r, 2=theta, 3=phi
    print(" Examples 8.2 & 8.4 - the wormhole geometry (t, r, theta, phi)\n")
    print(f"   Gamma^r_thth    = {G[1][2][2]}              (Hartle Eq. 8.18: -r)")
    print(f"   Gamma^r_phiphi  = {G[1][3][3]}     (Hartle Eq. 8.18: -r sin^2 theta)")
    print(f"   Gamma^th_rth    = {G[2][1][2]}        (Hartle Eq. 8.18: r/(b^2+r^2))")
    print(f"   Gamma^th_phiphi = {G[2][3][3]}  (Hartle Eq. 8.18: -sin th cos th)")
    print(f"   Gamma^phi_rphi  = {G[3][1][3]}        (Hartle Eq. 8.18: r/(b^2+r^2))")
    print(f"   Gamma^phi_thphi = {G[3][2][3]}         (Hartle Eq. 8.18: cot theta)")
    print("-" * 56)


if __name__ == "__main__":
    _example_8_1_3()
    _example_8_2_4()
