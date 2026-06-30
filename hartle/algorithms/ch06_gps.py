"""Section 6 - the equivalence principle and gravitational redshift.

Einstein's "happiest thought": a freely falling observer feels no gravity, and someone
sealed in a windowless accelerating box cannot tell the acceleration from a gravitational
field. Locally, gravity *is* acceleration. That single idea forces a startling
consequence - clocks deeper in a gravitational potential run slow - with no field
equations yet in sight.

A photon climbing out of a potential well loses frequency (the gravitational redshift).
To leading order, over a height h in a uniform field g,

    Delta nu / nu = -g h / c^2 ,

and exactly, in Schwarzschild geometry, the rate of a static clock at radius r relative
to one at infinity is

    clock_rate(r) = sqrt(g_tt) = sqrt(1 - 2 G M / (r c^2)) .

This is not a curiosity. The Global Positioning System trilaterates your position from
the travel time of signals at the speed of light, so a clock error Delta t becomes a
range error c * Delta t. Satellite clocks gain ~+45.7 us/day from being higher in
Earth's potential (general relativity) and lose ~-7.2 us/day from their orbital speed
(special relativity); the net +38.5 us/day, left uncorrected, would drift your fix by
~11 km every day. GPS is general relativity you carry in your pocket.

Run ``python -m hartle.algorithms.ch06_gps`` for the worked examples.
"""

import numpy as np

# --- physical constants (SI) ---------------------------------------------
G = 6.674e-11               # gravitational constant, m^3 kg^-1 s^-2
C = 299792458.0             # speed of light, m/s
G_EARTH = 9.80665           # standard surface gravity, m/s^2
GM_EARTH = 3.986004418e14   # Earth's standard gravitational parameter GM, m^3/s^2
R_EARTH = 6.371e6           # mean Earth radius (ground clock), m
R_GPS = 2.656e7             # GPS orbital radius from Earth's centre (~26,560 km), m
SECONDS_PER_DAY = 86400.0

# Sun, for the solar gravitational redshift example.
GM_SUN = 1.32712440e20      # m^3/s^2
R_SUN = 6.957e8             # m


def redshift_uniform(h, g=G_EARTH):
    """Fractional gravitational redshift Delta nu/nu = g h / c^2 of a photon climbing a
    height h in a uniform field g (weak-field limit). Pound & Rebka measured this over
    h = 22.5 m at Harvard in 1959, where it is only ~2.45e-15."""
    return g * h / C**2


def clock_rate(r, GM=GM_EARTH):
    """Rate of a static clock at radius r relative to one at infinity, in Schwarzschild
    geometry:  sqrt(1 - 2 G M / (r c^2)).  Always < 1, and smaller for smaller r, so a
    clock deeper in the potential ticks slower. As r -> 2GM/c^2 the rate -> 0: a clock at
    a black-hole horizon appears frozen (infinite redshift)."""
    return np.sqrt(1.0 - 2.0 * GM / (r * C**2))


def redshift_schwarzschild(r_emit, r_obs, GM=GM_EARTH):
    """Exact frequency ratio nu_obs/nu_emit for a photon emitted at r_emit and observed
    at r_obs:  clock_rate(r_emit)/clock_rate(r_obs). For r_obs > r_emit this is < 1 (the
    photon is redshifted as it climbs out)."""
    return clock_rate(r_emit, GM) / clock_rate(r_obs, GM)


def gravitational_rate_difference(r_low, r_high, GM=GM_EARTH):
    """Leading-order fractional rate by which the HIGHER clock runs fast relative to the
    lower one:  (GM/c^2)(1/r_low - 1/r_high). Positive - the higher clock gains time."""
    return (GM / C**2) * (1.0 / r_low - 1.0 / r_high)


def orbital_speed(r, GM=GM_EARTH):
    """Circular orbital speed v = sqrt(GM/r)."""
    return np.sqrt(GM / r)


def velocity_rate_difference(v):
    """Leading-order fractional rate by which a clock moving at speed v runs SLOW
    (special-relativistic time dilation):  v^2 / (2 c^2)."""
    return v**2 / (2.0 * C**2)


def gps_shifts_per_day(r_ground=R_EARTH, r_sat=R_GPS, GM=GM_EARTH):
    """The GPS clock budget for a satellite clock versus a ground clock, in microseconds
    per day. Returns ``(grav_us, vel_us, net_us)``:

      grav_us > 0 : general relativity - the higher clock runs fast,
      vel_us  < 0 : special relativity - the orbiting clock runs slow,
      net_us      : their sum (~+38.5 us/day for the real GPS constellation)."""
    grav = gravitational_rate_difference(r_ground, r_sat, GM)   # satellite gains (GR)
    vel = -velocity_rate_difference(orbital_speed(r_sat, GM))    # satellite loses (SR)
    to_us_per_day = SECONDS_PER_DAY * 1e6
    return grav * to_us_per_day, vel * to_us_per_day, (grav + vel) * to_us_per_day


def gps_position_error_per_day(net_us=None):
    """Daily position drift (metres) if the net clock offset is left uncorrected. GPS
    infers range from signal travel time, so a clock error Delta t misreads range by
    c * Delta t."""
    if net_us is None:
        net_us = gps_shifts_per_day()[2]
    return C * (net_us * 1e-6)


def crossover_radius(r_ground=R_EARTH):
    """Orbital radius at which the gravitational speed-up exactly cancels the velocity
    slow-down, so a satellite clock keeps pace with the ground:  r = 3 r_ground / 2
    (about 3185 km altitude). Below it a clock runs net-slow; above it, net-fast."""
    return 1.5 * r_ground


def _example():
    print("-" * 62)
    print(" Equivalence principle & gravitational redshift (Sec 6)\n")

    z = redshift_uniform(22.5)
    print(f" Pound-Rebka tower (h = 22.5 m):")
    print(f"   Delta nu/nu = g h / c^2 = {z:.3e}   (measured 1959: ~2.5e-15)\n")

    z_sun = 1.0 - redshift_schwarzschild(R_SUN, 1e30, GM_SUN)   # observed far away
    print(f" Sun's surface, seen from far away:")
    print(f"   gravitational redshift z = {z_sun:.3e}   (~636 m/s equivalent)\n")

    grav, vel, net = gps_shifts_per_day()
    print(f" GPS clock budget (satellite vs ground), microseconds/day:")
    print(f"   gravitational (higher -> faster) : {grav:+6.1f}")
    print(f"   velocity      (moving -> slower) : {vel:+6.1f}")
    print(f"   ------------------------------------------")
    print(f"   net offset                       : {net:+6.1f}  us/day")
    print(f"   uncorrected position drift       : {gps_position_error_per_day(net)/1000:5.1f}  km/day")
    alt = (crossover_radius() - R_EARTH) / 1e3
    print(f"\n grav and velocity effects cancel at altitude {alt:.0f} km (r = 1.5 R_earth)")
    print("-" * 62)


if __name__ == "__main__":
    _example()
