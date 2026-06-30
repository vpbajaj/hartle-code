"""Sections 20-22 - the Einstein field equation  G_{mu nu} = 8 pi T_{mu nu}.

"Spacetime tells matter how to move; matter tells spacetime how to curve." The left side
is pure geometry: the Einstein tensor G_{mu nu} = R_{mu nu} - (1/2) R g_{mu nu}, built from
the metric and its first two derivatives. The right side is the stress-energy tensor
T_{mu nu} - the density and flux of energy and momentum. With G = c = 1,

    G_{mu nu} = 8 pi T_{mu nu}.

Why *this* combination of curvature? Local conservation of energy-momentum requires
nabla_mu T^{mu nu} = 0, and the only symmetric rank-2 tensor built from the metric whose
divergence vanishes identically - by the contracted Bianchi identity nabla_mu G^{mu nu} = 0 -
is G_{mu nu} (plus a constant times g_{mu nu}, the cosmological term). The constant 8 pi is
then fixed by demanding the Newtonian limit  nabla^2 Phi = 4 pi rho.

For a perfect fluid at rest, T^{mu}_{nu} = diag(-rho, p, p, p). A striking GR feature is that
PRESSURE GRAVITATES: the active gravitational mass density is rho + 3p, not rho. When
rho + 3p < 0 (e.g. a cosmological constant, p = -rho) gravity *repels* - the engine of
cosmic acceleration.

Run ``python -m hartle.algorithms.ch20_einstein`` for the worked examples.
"""

import numpy as np

# kappa in G_{mu nu} = kappa T_{mu nu}, geometrized units G = c = 1.
EINSTEIN_CONSTANT = 8.0 * np.pi


def perfect_fluid_T(rho, p):
    """Mixed stress-energy T^mu_nu = diag(-rho, p, p, p) of a perfect fluid in its rest
    frame, signature (-,+,+,+):  T^0_0 = -rho (energy density), T^i_i = p (pressure)."""
    return np.diag([-rho, p, p, p])


def trace_T(rho, p):
    """Trace T = T^mu_mu = -rho + 3p."""
    return -rho + 3.0 * p


def eos_w(rho, p):
    """Equation-of-state parameter w = p/rho. Dust 0, radiation 1/3, vacuum/Lambda -1."""
    return p / rho


def active_gravitational_density(rho, p):
    """The combination that gravitates in GR: rho + 3p (from the trace-reversed field
    equation, R_{00} = 4 pi (rho + 3p) in the Newtonian limit). Newton uses rho alone; GR
    adds 3p, so pressure gravitates. If rho + 3p < 0 (w < -1/3) gravity is *repulsive*."""
    return rho + 3.0 * p


def enclosed_mass(r, rho):
    """Newtonian enclosed mass  m(r) = integral_0^r 4 pi r'^2 rho(r') dr'  (cumulative
    trapezoid over the radial grid ``r``)."""
    integrand = 4.0 * np.pi * r**2 * rho
    dm = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r)
    return np.concatenate([[0.0], np.cumsum(dm)])


def newtonian_potential(r, rho):
    """Solve the Newtonian limit  nabla^2 Phi = 4 pi rho  for a spherical density rho(r),
    using dPhi/dr = m(r)/r^2 and the exterior boundary value Phi(r_max) = -M_tot/r_max.
    Returns Phi(r). This is exactly what  G_{mu nu} = 8 pi T_{mu nu}  reduces to for weak,
    slowly varying fields."""
    m = enclosed_mass(r, rho)
    M = m[-1]
    dPhidr = np.divide(m, r**2, out=np.zeros_like(r, dtype=float), where=r > 0)
    Phi = np.empty_like(r, dtype=float)
    Phi[-1] = -M / r[-1]
    for i in range(len(r) - 2, -1, -1):
        Phi[i] = Phi[i + 1] - 0.5 * (dPhidr[i + 1] + dPhidr[i]) * (r[i + 1] - r[i])
    return Phi


def _example():
    print("-" * 64)
    print(" The Einstein equation  G_mn = 8 pi T_mn  (Sec 20-22),  G = c = 1\n")
    print(f" Einstein constant  kappa = 8 pi = {EINSTEIN_CONSTANT:.4f}")
    print(f" (fixed by the Newtonian limit  nabla^2 Phi = 4 pi rho)\n")

    print(" perfect-fluid stress-energy  T^mu_nu = diag(-rho, p, p, p),  and rho + 3p:")
    for name, rho, p in [("dust       ", 1.0, 0.0),
                         ("radiation  ", 1.0, 1.0 / 3.0),
                         ("vacuum (L) ", 1.0, -1.0)]:
        grav = active_gravitational_density(rho, p)
        verdict = "attracts" if grav > 0 else ("neutral" if grav == 0 else "REPELS")
        print(f"   {name}: w = {eos_w(rho, p):+.3f},  rho+3p = {grav:+.2f}  ->  {verdict}")

    print("\n Newtonian limit: uniform sphere (M = 1, R = 1):")
    r = np.linspace(1e-3, 3.0, 4000)
    rho = np.where(r < 1.0, 3.0 / (4.0 * np.pi), 0.0)     # M = 4/3 pi R^3 rho0 = 1
    Phi = newtonian_potential(r, rho)
    for rv in (0.0, 1.0, 2.0):
        i = int(np.argmin(np.abs(r - rv)))
        print(f"   Phi(r={rv:.0f}) = {Phi[i]:+.3f}   (exact: "
              f"{-1.5 if rv == 0 else (-1.0 if rv == 1 else -0.5):+.3f})")
    print(f"   total mass M = {enclosed_mass(r, rho)[-1]:.3f}   ->  exterior Phi = -M/r")
    print("-" * 64)


if __name__ == "__main__":
    _example()
