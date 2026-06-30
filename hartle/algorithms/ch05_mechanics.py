"""Section 5 - special relativistic mechanics: four-momentum and E = mc^2.

Newtonian momentum ``m v`` and kinetic energy ``(1/2) m v^2`` are the low-speed
shadows of a single four-vector. The four-velocity ``u^a = dx^a/dtau`` is a unit
timelike vector (``u.u = -1``), and the four-momentum

    p^a = m u^a = (E, p_vec),    E = gamma m,    p_vec = gamma m v_vec     (c = 1)

obeys the mass-shell relation

    p.p = -E^2 + |p_vec|^2 = -m^2     ->     E^2 = |p_vec|^2 + m^2 .

Two facts fall straight out. At rest ``E = m`` - this *is* E = mc^2, the rest energy.
And a massless particle (``m = 0``) has ``E = |p_vec|`` and rides the light cone
(``p.p = 0``), tying back to the null separations of Sec 4.

Because four-momentum is conserved in every interaction, the *invariant mass* of a
system, ``M = sqrt(-P.P)`` for the total ``P``, is the same in every frame. That single
fact fixes the rest mass of collision products (kinetic energy can turn into mass) and
the threshold energy to create new particles (e.g. the antiproton).

Run ``python -m hartle.algorithms.ch05_mechanics`` for the worked examples.
"""

import numpy as np

from hartle.algorithms.ch04_sr import gamma

# Metric, signature (-, +, +, +), c = 1. Same eta the Sec 4 notebook introduced.
ETA = np.diag([-1.0, 1.0, 1.0, 1.0])

# A real mass for the worked examples: the proton rest energy, in MeV.
M_PROTON_MEV = 938.272


def four_velocity(v):
    """Four-velocity u^a = gamma (1, v, 0, 0) for motion at speed v along x (c = 1).
    It is a *unit* timelike vector: u.u = -gamma^2 (1 - v^2) = -1 for every v, which
    is exactly why p.p = (m u).(m u) = -m^2."""
    g = gamma(v)
    return np.array([g, g * v, 0.0, 0.0])


def four_momentum(m, v):
    """Four-momentum p^a = (E, px, 0, 0) of mass m moving at speed v along x (c = 1):
    E = gamma m (energy), px = gamma m v (momentum). Just m times the four-velocity."""
    g = gamma(v)
    return np.array([g * m, g * m * v, 0.0, 0.0])


def energy(m, v):
    """Relativistic energy E = gamma m (c = 1). At v = 0 this is the rest energy E = m
    - i.e. E = mc^2 with c restored. Diverges as v -> 1, which is why m > 0 can't reach c."""
    return gamma(v) * m


def momentum(m, v):
    """Relativistic 3-momentum magnitude p = gamma m v (c = 1). For v << 1 this is the
    Newtonian m v; the gamma is the relativistic correction."""
    return gamma(v) * m * v


def kinetic_energy(m, v):
    """Kinetic energy K = E - m = (gamma - 1) m. A Taylor expansion gives
    K -> (1/2) m v^2 as v -> 0, recovering Newton."""
    return (gamma(v) - 1.0) * m


def invariant_mass(P):
    """Invariant mass M = sqrt(-P.P) of a four-momentum P = (E, px, py, pz), with the
    metric eta = diag(-1, 1, 1, 1):  M = sqrt(E^2 - |p_vec|^2).

    For one particle this returns its rest mass. For the SUM of several four-momenta it
    returns the rest mass of the whole system - a frame-independent number, which is the
    quantity all of collision kinematics turns on."""
    P = np.asarray(P, dtype=float)
    m2 = -(P @ ETA @ P)          # = E^2 - |p_vec|^2
    return float(np.sqrt(m2)) if m2 > 0.0 else 0.0


def photon_momentum(E, direction=(1.0, 0.0, 0.0)):
    """Four-momentum of a photon of energy E moving along ``direction`` (c = 1). A photon
    is massless: p.p = 0 and E = |p_vec|, so it sits exactly on the light cone of Sec 4."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    return np.array([E, *(E * d)])


def inelastic_collision(m1, v1, m2, v2):
    """Perfectly inelastic head-on collision along x: two masses meet and stick.
    Four-momentum is conserved, so the product four-momentum is P = p1 + p2. Returns
    ``(M, V)``: the rest mass and velocity of the product. Because the kinetic energy is
    absorbed as rest mass, M > m1 + m2 - this is E = mc^2 made concrete (the extra mass
    of a hot/compound body *is* its internal energy)."""
    P = four_momentum(m1, v1) + four_momentum(m2, v2)
    M = invariant_mass(P)
    V = P[1] / P[0]              # p_x / E
    return M, V


def threshold_kinetic_energy(m, M_final):
    """Minimum beam kinetic energy for  (beam, mass m) + (target, mass m, at rest)
    -> products of total rest mass ``M_final``.

    At threshold the products are all at rest in the centre-of-momentum frame, so the
    invariant mass of the system equals M_final. With the target at rest,

        s = 2 m^2 + 2 m E_lab = M_final^2   ->   K = E_lab - m = (M_final^2 - 4 m^2)/(2 m).

    For antiproton production  p p -> p p p pbar  (M_final = 4 m_p) this gives K = 6 m_p:
    you must supply six proton rest energies of kinetic energy, not four, because momentum
    conservation forbids making the products at rest in the lab."""
    return (M_final**2 - 4.0 * m**2) / (2.0 * m)


def _example():
    print("-" * 62)
    print(" Special relativistic mechanics (Sec 5),  c = 1\n")

    m, v = 1.0, 0.8
    P = four_momentum(m, v)
    print(f" mass m=1 at v=0.8:")
    print(f"   four-momentum (E, px) = ({P[0]:.4f}, {P[1]:.4f})")
    print(f"   kinetic energy  K = (gamma-1) m = {kinetic_energy(m, v):.4f}")
    print(f"   mass shell      E^2 - p^2       = {P[0]**2 - P[1]**2:.4f}   (= m^2 = 1)")
    print(f"   four-velocity   u.u             = {four_velocity(v) @ ETA @ four_velocity(v):+.4f}   (= -1)\n")

    M, V = inelastic_collision(1.0, 0.8, 1.0, -0.8)
    print(f" head-on inelastic collision, two m=1 at +/-0.8 (they stick):")
    print(f"   product rest mass M = {M:.4f}   (> 2: kinetic energy became mass), V = {V:+.3f}\n")

    K = threshold_kinetic_energy(M_PROTON_MEV, 4 * M_PROTON_MEV)
    print(f" antiproton threshold   p p -> p p p pbar:")
    print(f"   K = 6 m_p = {K:.1f} MeV = {K / 1000:.3f} GeV\n")

    g = photon_momentum(2.0, (1.0, 0.0, 0.0))
    print(f" photon of energy 2:  (E, px) = ({g[0]:.3f}, {g[1]:.3f})")
    print(f"   invariant mass = {invariant_mass(g):.2e}   (massless: p.p = 0, E = |p|)")
    print("-" * 62)


if __name__ == "__main__":
    _example()
