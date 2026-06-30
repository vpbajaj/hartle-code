"""Section 4 - principles of special relativity.

The flat-spacetime stage on which general relativity is later built. The speed of
light is the same for every observer, so time and space mix: a boost to a frame
moving at velocity v (in units where c = 1) is the Lorentz transformation

    t' = gamma (t - v x),   x' = gamma (x - v t),   gamma = 1/sqrt(1 - v^2),

which leaves the spacetime interval

    s^2 = -t^2 + x^2

unchanged. From this follow relativistic velocity addition (you can never reach c),
time dilation (moving clocks run slow), and the twin paradox - whose resolution,
that the inertial worldline has the *longest* proper time, is the seed of the
geodesic principle in Sec 8.

Run ``python -m hartle.algorithms.ch04_sr`` for the worked examples.
"""

import numpy as np


def gamma(v):
    """Lorentz factor 1/sqrt(1 - v^2) (c = 1)."""
    return 1.0 / np.sqrt(1.0 - v**2)


def lorentz_boost(t, x, v):
    """Boost the event (t, x) to a frame moving at velocity v (c = 1):
        t' = gamma (t - v x),   x' = gamma (x - v t).
    Returns (t', x')."""
    g = gamma(v)
    return g * (t - v * x), g * (x - v * t)


def interval(t, x):
    """The (squared) spacetime interval s^2 = -t^2 + x^2 (invariant under boosts)."""
    return -t**2 + x**2


def velocity_addition(u, v):
    """Relativistic addition of velocities (c = 1): w = (u + v)/(1 + u v).
    Stays below 1 for any |u|, |v| < 1."""
    return (u + v) / (1.0 + u * v)


def length_contraction(L0, v):
    """Length of a moving ruler of rest length L0, measured in the lab: L0 / gamma(v).
    The partner of time dilation - a moving ruler is shortened by 1/gamma."""
    return L0 / gamma(v)


def classify_interval(t, x, tol=1e-12):
    """Classify the interval from the origin to event (t, x) by the sign of s^2:
    'timelike' (s^2 < 0, inside the light cone), 'null' (s^2 = 0, on it), or
    'spacelike' (s^2 > 0, outside). This is the causal structure: only timelike-
    or null-separated events can influence one another."""
    s2 = interval(t, x)
    if abs(s2) <= tol:
        return "null"
    return "timelike" if s2 < 0 else "spacelike"


def minkowski_metric():
    """The Minkowski metric eta_ab = diag(-1, 1, 1, 1): the spacetime interval
    written as a metric, ds^2 = eta_ab dx^a dx^b. General relativity is what you
    get by replacing this constant eta with a position-dependent g_ab(x)."""
    return np.diag([-1.0, 1.0, 1.0, 1.0])


def twin_proper_times(v, T):
    """Twin paradox. The stay-at-home twin is inertial and ages 2T; the traveller
    flies out at speed v for coordinate time T and returns, ageing 2T/gamma.
    Returns ``(tau_home, tau_traveller)``."""
    return 2.0 * T, 2.0 * T / gamma(v)


def _example():
    v = 0.8
    print("-" * 56)
    print(" Special relativity (Sec 4),  c = 1\n")
    print(f" Lorentz factor at v=0.8 : gamma = {gamma(v):.4f}")
    tp, xp = lorentz_boost(1.0, 0.0, v)
    print(f" boost of (t,x)=(1,0)    : (t',x') = ({tp:.4f}, {xp:.4f})")
    print(f" velocity addition 0.8+0.8 = {velocity_addition(0.8, 0.8):.4f}  (< 1: can't reach c)")
    home, trav = twin_proper_times(v, 10.0)
    print(f" twin paradox (v=0.8, T=10): home ages {home:.1f}, traveller ages {trav:.1f}")
    print("-" * 56)


if __name__ == "__main__":
    _example()
