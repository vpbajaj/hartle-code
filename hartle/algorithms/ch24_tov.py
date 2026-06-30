"""Section 24 - relativistic stars: the Tolman-Oppenheimer-Volkoff equation.

A static, spherically symmetric star in equilibrium obeys hydrostatic balance - pressure
holding gravity at bay. In Newtonian gravity that is  dp/dr = -rho m/r^2, and a stiff
enough gas can support any mass. General relativity sharpens it to the TOV equation
(G = c = 1):

    dm/dr = 4 pi r^2 rho
    dp/dr = -(rho + p)(m + 4 pi r^3 p) / [ r (r - 2m) ] .

Every difference from Newton makes gravity *stronger*: the factor (rho + p) because
pressure has inertia and weight; the term (m + 4 pi r^3 p) because pressure itself
gravitates (notebook 20's rho + 3p, integrated); and the denominator (r - 2m) from
spacetime curvature. Because adding mass raises the pressure, which then *adds* to the
pull, the support runs away: there is a MAXIMUM MASS no cold star can exceed. Above it
collapse to a black hole is unavoidable - neutron stars top out near 2 M_sun.

A uniform-density star has the closed-form interior-Schwarzschild solution, whose central
pressure diverges at the compactness  2M/R = 8/9  (Buchdahl's bound - no static star can
be more compact).

Run ``python -m hartle.algorithms.ch24_tov`` for the worked examples.
"""

import numpy as np
from scipy.integrate import solve_ivp

M_SUN_KM = 1.477                       # geometrized solar mass, km  (G M_sun / c^2)
BUCHDAHL_COMPACTNESS = 8.0 / 9.0       # max 2M/R for any static star (Buchdahl 1959)


def polytrope_rho_of_p(K, Gamma=2.0):
    """Density as a function of pressure for the polytrope p = K rho^Gamma (G = c = 1).
    Gamma = 2 (n = 1) is a standard neutron-star toy; K sets the stiffness/scale (km^2)."""
    return lambda p: (max(p, 0.0) / K)**(1.0 / Gamma)


def tov_rhs(r, y, eos_rho):
    """TOV right-hand side for y = [m, p]  (G = c = 1):

        dm/dr = 4 pi r^2 rho
        dp/dr = -(rho + p) (m + 4 pi r^3 p) / [ r (r - 2 m) ] ,   rho = eos_rho(p).

    The three pieces beyond Newton's -rho m / r^2 -- (rho + p), the +4 pi r^3 p, and
    1/(r - 2m) -- each strengthen gravity, which is why a maximum mass exists."""
    m, p = y
    if p <= 0.0:
        return [0.0, 0.0]
    rho = eos_rho(p)
    dm = 4.0 * np.pi * r**2 * rho
    dp = -(rho + p) * (m + 4.0 * np.pi * r**3 * p) / (r * (r - 2.0 * m))
    return [dm, dp]


def solve_tov(pc, K=200.0, Gamma=2.0, r_max=100.0):
    """Integrate the TOV equations outward from the centre (central pressure pc) to the
    surface (p -> 0). Returns ``(R_km, M_solar)`` - the stellar radius and mass."""
    eos = polytrope_rho_of_p(K, Gamma)
    rho_c = eos(pc)
    r0 = 1e-6
    y0 = [4.0 / 3.0 * np.pi * r0**3 * rho_c, pc]

    def surface(r, y, *args):
        return y[1] - 1e-12 * pc
    surface.terminal = True
    surface.direction = -1

    sol = solve_ivp(tov_rhs, [r0, r_max], y0, args=(eos,), events=surface,
                    rtol=1e-8, atol=1e-12, max_step=0.01)
    R = sol.t_events[0][0]
    M = sol.y_events[0][0][0]
    return R, M / M_SUN_KM


def mass_radius_curve(pc_array, K=200.0, Gamma=2.0):
    """Sweep central pressure -> arrays ``(R_km, M_solar)`` tracing the mass-radius relation.
    Unlike a Newtonian polytrope, the GR curve turns over: there is a maximum mass."""
    R = np.empty_like(pc_array, dtype=float)
    M = np.empty_like(pc_array, dtype=float)
    for i, pc in enumerate(pc_array):
        R[i], M[i] = solve_tov(pc, K, Gamma)
    return R, M


def max_mass(K=200.0, Gamma=2.0, n=60):
    """Maximum stellar mass ``(M_solar, R_km)`` over a sweep of central pressures."""
    pc = np.logspace(-4.0, 0.7, n)
    R, M = mass_radius_curve(pc, K, Gamma)
    i = int(np.argmax(M))
    return M[i], R[i]


def central_pressure_uniform(M, R, rho):
    """Central pressure of a uniform-density (interior-Schwarzschild) star, G = c = 1:

        p_c = rho * (1 - sqrt(1 - 2M/R)) / (3 sqrt(1 - 2M/R) - 1).

    It diverges as 2M/R -> 8/9 (Buchdahl): no uniform star can be more compact, and the
    bound generalizes to 2M/R <= 8/9 for any star whose density falls outward."""
    s = np.sqrt(1.0 - 2.0 * M / R)
    return rho * (1.0 - s) / (3.0 * s - 1.0)


def _example():
    print("-" * 64)
    print(" Relativistic stars: the TOV equation (Sec 24),  G = c = 1\n")

    Mmax, Rmax = max_mass(K=200.0)
    print(f" toy neutron star  (Gamma = 2 polytrope, K = 200 km^2):")
    print(f"   maximum mass  M_max = {Mmax:.2f} M_sun   at radius R = {Rmax:.1f} km")
    print(f"   compactness   2M/R  = {2 * Mmax * M_SUN_KM / Rmax:.2f}   (< Buchdahl 8/9 = {BUCHDAHL_COMPACTNESS:.3f})\n")

    R, M = solve_tov(3e-4, K=200.0)
    print(f"   a lighter star (pc = 3e-4): M = {M:.2f} M_sun, R = {R:.1f} km\n")

    print(" the three GR corrections to Newton's  dp/dr = -rho m / r^2  (at r=5, m=0.3, p=1e-3, rho=0.07):")
    r, m, p, rho = 5.0, 0.3, 1e-3, 0.07
    print(f"   (rho+p)/rho            = {(rho + p) / rho:.4f}   (pressure has weight)")
    print(f"   (m+4pi r^3 p)/m        = {(m + 4 * np.pi * r**3 * p) / m:.4f}   (pressure gravitates)")
    print(f"   r/(r-2m)               = {r / (r - 2 * m):.4f}   (spacetime curvature)")
    print("   all > 1 -> GR gravity is stronger -> a maximum mass exists\n")

    print(" Buchdahl bound (uniform-density star), central pressure in units of rho:")
    for comp in (0.4, 0.7, 0.85, 0.888):
        pc = central_pressure_uniform(comp / 2.0, 1.0, 1.0)      # M = comp*R/2, R = 1, rho = 1
        print(f"   2M/R = {comp:.3f}:  p_c/rho = {pc:8.2f}")
    print(f"   -> diverges at 2M/R = 8/9 = {BUCHDAHL_COMPACTNESS:.3f}")
    print("-" * 64)


if __name__ == "__main__":
    _example()
