"""Section 16 - gravitational waves: ripples in the metric.

Far from its source a weak gravitational field is the flat metric plus a small ripple,
g_{ab} = eta_{ab} + h_{ab} with |h| << 1. In the transverse-traceless (TT) gauge a wave
travelling along z carries just two numbers, the polarization amplitudes h_+ and h_x, and
it is *transverse*: it stretches and squeezes only the plane perpendicular to its motion.
A free test mass at transverse position x^j is displaced, to first order, by

    dx^i = (1/2) h_{ij} x^j ,     h_{ij} = [[h_+, h_x], [h_x, -h_+]] .

So a ring of free masses oscillates into an ellipse - stretch along x while squeeze along y
for '+', the same pattern rotated 45 deg for 'x'. (Two polarizations at 45 deg, not 90 deg
as for light, because the graviton is spin-2.) Because h_{ij} is traceless the ring's area
is preserved: space is only reshaped, not dilated.

This is what an interferometer such as LIGO measures: a fractional arm-length change
dL/L = (1/2) h, with h ~ 1e-21 - about 1e-18 m across a 4 km arm, a thousandth of a proton.

A binary of masses m1, m2 radiates at *twice* its orbital frequency, with amplitude set by
the chirp mass M_c = (m1 m2)^{3/5}/(m1+m2)^{1/5}:

    h ~ (4/D) (G M_c/c^2)^{5/3} (pi f_gw / c)^{2/3} .

Run ``python -m hartle.algorithms.ch16_gw`` for the worked examples.
"""

import numpy as np

# --- constants (SI) ------------------------------------------------------
G = 6.674e-11               # m^3 kg^-1 s^-2
C = 299792458.0             # m/s
M_SUN = 1.98892e30          # kg
MPC = 3.0857e22             # megaparsec, m
PROTON_RADIUS = 8.4e-16     # m, for the "smaller than a proton" comparison


def strain_tensor(h_plus, h_cross):
    """Transverse strain matrix h_ij = [[h+, hx], [hx, -h+]] in the plane perpendicular to
    the wave's direction of travel. Traceless (area-preserving) and symmetric."""
    return np.array([[h_plus, h_cross], [h_cross, -h_plus]])


def displace_ring(phase, A_plus=1.0, A_cross=0.0, n=200):
    """Distort a unit ring of free test masses by a passing GW, via dx^i = (1/2) h_ij x^j
    with h+ = A_plus cos(phase), hx = A_cross cos(phase). Returns (X, Y) of the displaced
    ring. (Amplitudes are exaggerated for plotting; the map is linear in h.)"""
    th = np.linspace(0.0, 2.0 * np.pi, n)
    x, y = np.cos(th), np.sin(th)
    hp, hx = A_plus * np.cos(phase), A_cross * np.cos(phase)
    X = x + 0.5 * (hp * x + hx * y)
    Y = y + 0.5 * (hx * x - hp * y)
    return X, Y


def chirp_mass(m1, m2):
    """Chirp mass M_c = (m1 m2)^{3/5} / (m1 + m2)^{1/5} - the mass combination that fixes
    both the GW amplitude and the inspiral rate. For equal masses, M_c = m / 2^{1/5}."""
    return (m1 * m2)**0.6 / (m1 + m2)**0.2


def gw_frequency(f_orbital):
    """GW frequency = 2 * orbital frequency: the mass quadrupole returns to the same shape
    twice per orbit, so it radiates at double the orbital rate."""
    return 2.0 * f_orbital


def strain_amplitude(m1, m2, f_gw, D):
    """Characteristic GW strain amplitude from a circular binary at distance D:
        h = (4/D) (G M_c/c^2)^{5/3} (pi f_gw / c)^{2/3}.
    Dimensionless; for ~30 M_sun black holes at a few hundred Mpc this is ~1e-21."""
    Mc = chirp_mass(m1, m2)
    return (4.0 / D) * (G * Mc / C**2)**(5.0 / 3.0) * (np.pi * f_gw / C)**(2.0 / 3.0)


def detector_displacement(h, L):
    """Arm-length change dL = (1/2) h L for a detector of arm length L and strain h."""
    return 0.5 * h * L


def radiated_power(m1, m2, a):
    """Peters (1964) GW luminosity of a circular Newtonian binary of separation a:
        P = (32/5) (G^4/c^5) m1^2 m2^2 (m1 + m2) / a^5.
    This energy loss drives the inspiral (carried further in Sec 23)."""
    return (32.0 / 5.0) * (G**4 / C**5) * (m1**2 * m2**2 * (m1 + m2)) / a**5


def _example():
    print("-" * 62)
    print(" Gravitational waves (Sec 16)\n")

    # GW150914-like: two ~30 M_sun black holes, ~400 Mpc away, merging near f_gw ~ 150 Hz
    m1 = m2 = 30.0 * M_SUN
    D = 400.0 * MPC
    f_gw = 150.0
    Mc = chirp_mass(m1, m2)
    h = strain_amplitude(m1, m2, f_gw, D)
    dL = detector_displacement(h, 4000.0)

    print(f" a GW150914-like binary (30 + 30 M_sun, 400 Mpc):")
    print(f"   chirp mass        M_c = {Mc / M_SUN:.1f} M_sun")
    print(f"   GW frequency           = 2 x f_orb = {f_gw:.0f} Hz  (f_orb = {f_gw/2:.0f} Hz)")
    print(f"   strain amplitude   h   = {h:.2e}")
    print(f"   LIGO arm (4 km) moves  dL = {dL:.2e} m")
    print(f"     ... that is {dL / PROTON_RADIUS:.1e} proton radii - a tiny fraction of one proton.\n")

    # orbital separation when f_gw = 150 Hz, and the power radiated then (Peters)
    M_tot = m1 + m2
    omega = 2.0 * np.pi * (f_gw / 2.0)
    a = (G * M_tot / omega**2)**(1.0 / 3.0)              # Kepler
    P = radiated_power(m1, m2, a)
    print(f" near merger (f_gw = 150 Hz, separation a = {a/1e3:.0f} km):")
    print(f"   GW luminosity P = {P:.2e} W")
    print(f"   = {P / (M_SUN * C**2):.2e} (M_sun c^2)/s  -  briefly outshining all the stars in the sky.")
    print("-" * 62)


if __name__ == "__main__":
    _example()
