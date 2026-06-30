"""Sections 17-19 - cosmology: the expanding universe.

Assume the universe is homogeneous and isotropic on large scales (the cosmological
principle). That forces the Friedmann-Robertson-Walker metric

    ds^2 = -dt^2 + a(t)^2 [ dr^2/(1 - k r^2) + r^2 dOmega^2 ],

with one unknown function, the scale factor a(t), and a discrete curvature k in {-1, 0, +1}.
Feeding it into G_{mu nu} = 8 pi T_{mu nu} for a perfect fluid gives the Friedmann equations

    (a'/a)^2 = (8 pi/3) rho - k/a^2            (energy:       H^2 = ...)
    a''/a    = -(4 pi/3) (rho + 3p)            (acceleration: note rho + 3p)

and, from conservation, the continuity equation  rho' + 3 (a'/a)(rho + p) = 0, so a fluid
with p = w rho dilutes as  rho ~ a^{-3(1+w)}:  matter (w=0) ~ a^-3, radiation (1/3) ~ a^-4,
vacuum/Lambda (-1) stays constant. Because rho + 3p sets a'', ordinary matter *decelerates*
the expansion while a cosmological constant (rho + 3p < 0) *accelerates* it - the dark energy
that took over a few billion years ago.

It is convenient to use the density parameters Omega_i = rho_i / rho_crit with
rho_crit = 3 H0^2 / (8 pi G), so the Friedmann equation reads

    H(a)/H0 = E(a) = sqrt( Omega_r a^-4 + Omega_m a^-3 + Omega_k a^-2 + Omega_Lambda ).

Run ``python -m hartle.algorithms.ch18_cosmology`` for the worked examples.
"""

import numpy as np
from scipy.integrate import quad, solve_ivp

# --- constants & a Planck-2018-ish cosmology ------------------------------
G = 6.674e-11               # m^3 kg^-1 s^-2
C = 299792458.0             # m/s
MPC = 3.0857e22             # m
OMEGA_M = 0.315             # matter (dark + baryonic)
OMEGA_R = 9.2e-5            # radiation
OMEGA_L = 1.0 - OMEGA_M - OMEGA_R   # flat universe -> Lambda makes up the rest
H0_PLANCK = 67.7            # km/s/Mpc


def hubble_factor(a, Om=OMEGA_M, Or=OMEGA_R, OL=OMEGA_L):
    """Dimensionless Hubble rate E(a) = H(a)/H0 = sqrt(Or a^-4 + Om a^-3 + Ok a^-2 + OL),
    with Ok = 1 - Om - Or - OL. Equals 1 today (a = 1)."""
    Ok = 1.0 - Om - Or - OL
    return np.sqrt(Or * a**-4.0 + Om * a**-3.0 + Ok * a**-2.0 + OL)


def density_scaling(a, w):
    """How a fluid's density dilutes with expansion: rho(a)/rho_today = a^{-3(1+w)}.
    Matter w=0 -> a^-3 (volume); radiation w=1/3 -> a^-4 (volume + redshift);
    vacuum w=-1 -> a^0 (constant)."""
    return a**(-3.0 * (1.0 + w))


def redshift(a):
    """Cosmological redshift: 1 + z = 1/a, so z = 1/a - 1. Light's wavelength stretches in
    proportion to the scale factor while it travels - not a Doppler shift through space."""
    return 1.0 / a - 1.0


def critical_density(H0=H0_PLANCK):
    """Critical density rho_crit = 3 H0^2 / (8 pi G) in kg/m^3 (Omega = 1 -> spatially flat).
    H0 in km/s/Mpc."""
    H0_si = H0 * 1000.0 / MPC
    return 3.0 * H0_si**2 / (8.0 * np.pi * G)


def hubble_time_Gyr(H0=H0_PLANCK):
    """The Hubble time 1/H0 in Gyr (H0 in km/s/Mpc)."""
    return 977.8 / H0


def deceleration_q0(Om=OMEGA_M, Or=OMEGA_R, OL=OMEGA_L):
    """Deceleration parameter today, q0 = -a a''/a'^2 = Or + Om/2 - OL. Negative means the
    expansion is *accelerating* (dark energy wins)."""
    return Or + Om / 2.0 - OL


def age_of_universe(Om=OMEGA_M, Or=OMEGA_R, OL=OMEGA_L, H0=H0_PLANCK):
    """Age = (1/H0) integral_0^1 da / (a E(a)), returned in Gyr."""
    val, _ = quad(lambda a: 1.0 / (a * hubble_factor(a, Om, Or, OL)), 1e-8, 1.0)
    return val * hubble_time_Gyr(H0)


def scale_factor_evolution(Om=OMEGA_M, Or=OMEGA_R, OL=OMEGA_L, tau_future=1.2, n=700):
    """Integrate a(tau), tau = H0 t, from today (a = 1, a' = E(1) = 1) backward to the Big
    Bang (a -> 0) and forward, via the acceleration equation

        a'' = -1/2 ( Om a^-2 + 2 Or a^-3 - 2 OL a ).

    Returns ``(tau, a)`` with tau measured from today (tau < 0 in the past). Handles a
    recollapsing (closed, matter-dominated) universe, stopping at the Big Crunch."""
    def rhs(tau, y):
        a = y[0]
        return [y[1], -0.5 * (Om * a**-2.0 + 2.0 * Or * a**-3.0 - 2.0 * OL * a)]

    def hit_zero(tau, y):
        return y[0] - 1e-4
    hit_zero.terminal = True

    back = solve_ivp(rhs, [0.0, -2.5], [1.0, 1.0], events=hit_zero,
                     dense_output=True, rtol=1e-9, atol=1e-11, max_step=0.005)
    tb = back.t[-1]
    taus_b = np.linspace(tb, 0.0, n // 2)
    a_b = back.sol(taus_b)[0]

    fwd = solve_ivp(rhs, [0.0, tau_future], [1.0, 1.0], events=hit_zero,
                    dense_output=True, rtol=1e-9, atol=1e-11, max_step=0.005)
    taus_f = np.linspace(0.0, fwd.t[-1], n // 2)
    a_f = fwd.sol(taus_f)[0]

    tau = np.concatenate([taus_b, taus_f[1:]])
    a = np.concatenate([a_b, a_f[1:]])
    return tau, a


def _example():
    print("-" * 64)
    print(" Cosmology: the expanding universe (Sec 17-19)\n")
    print(f" critical density  rho_crit(H0=67.7) = {critical_density():.2e} kg/m^3")
    print(f"   (~{critical_density() / 1.67e-27:.1f} hydrogen atoms per cubic metre)\n")

    print(" density dilution  rho ~ a^{-3(1+w)}  (how each component thins as the universe grows):")
    for name, w in [("matter   ", 0.0), ("radiation", 1.0 / 3.0), ("vacuum/L ", -1.0)]:
        print(f"   {name} (w={w:+.2f}):  at a=1/2,  rho/rho_0 = {density_scaling(0.5, w):.1f}")

    print(f"\n today's expansion:  q0 = {deceleration_q0():+.3f}  ->  "
          f"{'accelerating' if deceleration_q0() < 0 else 'decelerating'}")
    print(f" age of the universe = {age_of_universe():.2f} Gyr   (Hubble time 1/H0 = {hubble_time_Gyr():.2f} Gyr)")
    age_eds = age_of_universe(Om=1.0, Or=0.0, OL=0.0)
    print(f" matter-only (Einstein-de Sitter) age = {age_eds:.2f} Gyr  (= 2/3 of the Hubble time)")
    print("-" * 64)


if __name__ == "__main__":
    _example()
