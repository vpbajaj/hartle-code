"""Section 23 - gravitational-wave emission and the Hulse-Taylor binary pulsar.

A binary's changing mass quadrupole radiates gravitational waves, draining orbital energy.
The Peters-Mathews luminosity (G = c = 1, circular orbit; with an eccentricity boost f(e))
is

    P = (32/5) (G^4/c^5) m1^2 m2^2 (m1+m2) / a^5  *  f(e),

so the orbit shrinks and the period shortens. Differentiating Kepler's law gives the
observable period derivative (Peters 1964)

    dP_b/dt = -(192 pi/5) (2 pi G/(c^3 P_b))^{5/3} (m1 m2/(m1+m2)^{1/3}) f(e).

For PSR B1913+16 - the Hulse-Taylor pulsar (Nobel 1993) - two ~1.4 M_sun neutron stars in a
7.75-hour orbit, this predicts dP_b/dt = -2.40e-12, matching three decades of timing to
~0.2%: the first proof that gravitational waves carry energy. The accumulating period change
shows up as a parabola in the "cumulative shift of periastron time," and the same inspiral,
run to its end, is the chirp LIGO hears.

Run ``python -m hartle.algorithms.ch23_gwemission`` for the worked examples.
"""

import numpy as np

# --- constants (SI) ------------------------------------------------------
G = 6.674e-11               # m^3 kg^-1 s^-2
C = 299792458.0             # m/s
M_SUN = 1.989e30            # kg
YEAR = 3.156e7              # s

# Hulse-Taylor pulsar PSR B1913+16 (Weisberg & Taylor)
HT_M1 = 1.4398              # M_sun (pulsar)
HT_M2 = 1.3886              # M_sun (companion)
HT_PB = 27906.98            # s (orbital period, 7.75 hr)
HT_E = 0.6171               # eccentricity
HT_PDOT_OBSERVED = -2.398e-12   # measured (galactic-corrected)


def eccentricity_enhancement(e):
    """Peters (1964) factor by which eccentricity boosts GW emission:
        f(e) = (1 + 73/24 e^2 + 37/96 e^4) / (1 - e^2)^{7/2}.
    f(0) = 1 (circular); f(0.617) ~ 11.8 for Hulse-Taylor."""
    return (1.0 + 73.0 / 24.0 * e**2 + 37.0 / 96.0 * e**4) / (1.0 - e**2)**3.5


def chirp_mass(m1, m2):
    """Chirp mass M_c = (m1 m2)^{3/5}/(m1+m2)^{1/5} (same units as the inputs)."""
    return (m1 * m2)**0.6 / (m1 + m2)**0.2


def semi_major_axis(m1, m2, P_b):
    """Orbital separation from Kepler's third law: a = [G M (P_b/2pi)^2]^{1/3}
    (masses in M_sun, P_b in s, a in m)."""
    M = (m1 + m2) * M_SUN
    return (G * M * (P_b / (2.0 * np.pi))**2)**(1.0 / 3.0)


def radiated_power(m1, m2, a, e=0.0):
    """Gravitational-wave luminosity (W) of a binary (Peters-Mathews):
        P = (32/5)(G^4/c^5) m1^2 m2^2 (m1+m2)/a^5 * f(e).
    Masses in M_sun, separation a in m."""
    M1, M2 = m1 * M_SUN, m2 * M_SUN
    return (32.0 / 5.0) * (G**4 / C**5) * (M1**2 * M2**2 * (M1 + M2)) / a**5 \
        * eccentricity_enhancement(e)


def period_decay_rate(m1, m2, P_b, e=0.0):
    """Orbital-period derivative dP_b/dt (dimensionless) from GW emission (Peters 1964):
        dP_b/dt = -(192 pi/5)(2 pi G/(c^3 P_b))^{5/3} (m1 m2/(m1+m2)^{1/3}) f(e).
    For Hulse-Taylor this is -2.40e-12 (matches observation to ~0.2%)."""
    M1, M2 = m1 * M_SUN, m2 * M_SUN
    prefactor = -(192.0 * np.pi / 5.0) * (2.0 * np.pi * G / (C**3 * P_b))**(5.0 / 3.0)
    return prefactor * (M1 * M2 / (M1 + M2)**(1.0 / 3.0)) * eccentricity_enhancement(e)


def merger_time(m1, m2, a0, e=0.0):
    """Circular-orbit inspiral time to coalescence (s):
        t = (5/256)(c^5/G^3) a0^4 / (m1 m2 (m1+m2)).
    Eccentricity shortens this sharply (not included here beyond a0); the highly eccentric
    Hulse-Taylor system actually merges ~3x sooner than the circular estimate."""
    M1, M2 = m1 * M_SUN, m2 * M_SUN
    return (5.0 / 256.0) * (C**5 / G**3) * a0**4 / (M1 * M2 * (M1 + M2))


def cumulative_periastron_shift(t, Pdot, P_b):
    """Cumulative shift of periastron time (s) after an elapsed time t (s) for a binary
    whose period drifts at rate Pdot:  ~ (1/2)(Pdot/P_b) t^2 -- the parabola Hulse & Taylor
    measured over decades."""
    return 0.5 * Pdot / P_b * t**2


def _example():
    print("-" * 66)
    print(" GW emission & the Hulse-Taylor binary pulsar (Sec 23)\n")

    a = semi_major_axis(HT_M1, HT_M2, HT_PB)
    Pdot = period_decay_rate(HT_M1, HT_M2, HT_PB, HT_E)
    print(f" PSR B1913+16:  m1 = {HT_M1} M_sun, m2 = {HT_M2} M_sun, P_b = {HT_PB/3600:.2f} hr, e = {HT_E}")
    print(f"   separation a            = {a:.3e} m  ({a/C:.2f} light-seconds)")
    print(f"   chirp mass M_c          = {chirp_mass(HT_M1, HT_M2):.3f} M_sun")
    print(f"   eccentricity factor f(e) = {eccentricity_enhancement(HT_E):.2f}")
    print(f"   GW luminosity P          = {radiated_power(HT_M1, HT_M2, a, HT_E):.2e} W")
    print(f"\n   dP_b/dt (GR)   = {Pdot:.3e}")
    print(f"   dP_b/dt (obs)  = {HT_PDOT_OBSERVED:.3e}    agreement {100*Pdot/HT_PDOT_OBSERVED:.1f}%\n")

    shift30 = cumulative_periastron_shift(30 * YEAR, Pdot, HT_PB)
    print(f"   cumulative periastron shift after 30 yr = {shift30:.1f} s  (the famous parabola)")
    t_merge = merger_time(HT_M1, HT_M2, a)
    print(f"   circular inspiral time = {t_merge/YEAR/1e6:.0f} Myr  (eccentricity -> ~300 Myr actual)")
    print("-" * 66)


if __name__ == "__main__":
    _example()
