"""Section 12.3 - horizon-penetrating coordinates for Schwarzschild.

The Schwarzschild (t, r) chart breaks down at r = 2M (the plunge notebook's
t -> infinity), even though the geometry there is smooth. Two coordinate changes
cure it:

* Tortoise coordinate r* = r + 2M ln|r/2M - 1|, and the ingoing
  Eddington-Finkelstein time v = t + r*. The (v, r) metric
      ds^2 = -(1 - 2M/r) dv^2 + 2 dv dr + r^2 dOmega^2
  has determinant -1 in the (v, r) block -- regular across r = 2M.

* Kruskal-Szekeres (T, X). In region I (r > 2M),
      X = sqrt(r/2M - 1) e^{r/4M} cosh(t/4M),
      T = sqrt(r/2M - 1) e^{r/4M} sinh(t/4M),
  and the metric ds^2 = (32 M^3/r) e^{-r/2M} (-dT^2 + dX^2) + r^2 dOmega^2 is
  manifestly regular at r = 2M. Light cones are 45 degrees everywhere; lines of
  constant r are hyperbolae X^2 - T^2 = (r/2M - 1) e^{r/2M}, lines of constant t
  are straight lines T/X = tanh(t/4M), the horizon is T = +/-X, and the
  singularity r = 0 is the hyperbola T^2 - X^2 = 1.

Run ``python -m hartle.algorithms.ch12_kruskal`` for the worked numbers.
"""

import numpy as np


def tortoise(r, M=1.0):
    """Tortoise coordinate r* = r + 2M ln|r/2M - 1|  (-> -inf as r -> 2M)."""
    return r + 2.0 * M * np.log(np.abs(r / (2.0 * M) - 1.0))


def ef_metric_det(r, M=1.0):
    """Determinant of the (v, r) block of the ingoing EF metric, = -1 for all r
    (in particular finite and nonzero at r = 2M -- the coordinates are regular)."""
    g_vv, g_vr, g_rr = -(1.0 - 2.0 * M / r), 1.0, 0.0
    return g_vv * g_rr - g_vr**2


def kruskal_TX(t, r, M=1.0):
    """Kruskal-Szekeres (T, X) from Schwarzschild (t, r).
    Region I (r > 2M): X = f cosh(t/4M), T = f sinh(t/4M);
    region II (r < 2M): X = f sinh(t/4M), T = f cosh(t/4M);  f = sqrt|r/2M-1| e^{r/4M}.
    Returns (T, X)."""
    f = np.sqrt(np.abs(r / (2.0 * M) - 1.0)) * np.exp(r / (4.0 * M))
    a = t / (4.0 * M)
    if r > 2.0 * M:
        return f * np.sinh(a), f * np.cosh(a)
    return f * np.cosh(a), f * np.sinh(a)


def kruskal_conformal_factor(r, M=1.0):
    """The factor F(r) in ds^2 = F(r)(-dT^2 + dX^2) + r^2 dOmega^2:
        F = (32 M^3 / r) e^{-r/2M}.  Finite and positive at r = 2M (= 16 M^2/e)."""
    return 32.0 * M**3 / r * np.exp(-r / (2.0 * M))


def _example():
    M = 1.0
    print("-" * 60)
    print(" Horizon-penetrating coordinates (Sec 12.3)\n")
    print(f" Schwarzschild g_rr = 1/(1-2M/r) at r=2.001M : {1/(1-2*M/2.001):.1f}  (blowing up)")
    print(f" ingoing EF (v,r) metric determinant         : {ef_metric_det(2.0, M):.1f}  (regular at 2M)")
    print(f" Kruskal conformal factor at r=2M             : {kruskal_conformal_factor(2.0, M):.4f}  (= 16M^2/e, finite)")
    T, X = kruskal_TX(3.0, 6.0, M)
    print(f"\n point (t=3M, r=6M) -> Kruskal (T,X) = ({T:.3f}, {X:.3f})")
    print(f"   identity  X^2 - T^2 = {X**2 - T**2:.4f}  vs  (r/2M-1)e^(r/2M) = {(6/2-1)*np.exp(6/2):.4f}")
    print("-" * 60)


if __name__ == "__main__":
    _example()
