"""§9.1-9.2 - Schwarzschild geometry.

Two facts about the Schwarzschild metric, both checked symbolically against
Appendix B: (1) it solves the *vacuum* Einstein equation, ``R_{ab} = 0``; and
(2) its Kretschmann scalar is ``K = 48 M^2 / r^6`` - finite at the horizon
``r = 2M`` (a mere coordinate singularity) but divergent at ``r = 0`` (the real
curvature singularity).

This is the result module for ``hartle_09_schwarzschild``; it is distinct from
``metrics.schwarzschild()``, which is the metric *constructor* it consumes.

Run ``python -m hartle.algorithms.ch09_schwarzschild`` to print the worked example.
"""

import sympy as sp

from .metrics import schwarzschild


def kretschmann_scalar():
    """Return the simplified Kretschmann scalar of Schwarzschild (``48 M^2/r^6``)."""
    return sp.simplify(schwarzschild().kretschmann())


def _example_9_schwarzschild():
    st = schwarzschild()
    r, M = st.coords[1], st.params["M"]
    ricci_zero = st.is_vacuum()
    K = sp.simplify(st.kretschmann())
    print("-" * 56)
    print(" §9.1-9.2 - Schwarzschild geometry\n")
    print(f"   Solves vacuum Einstein eqn (R_ab = 0) : {ricci_zero}")
    print(f"   Kretschmann  K = R_abcd R^abcd        : {K}")
    print(f"   matches Appendix B (48 M^2 / r^6)     : {(K - 48*M**2/r**6).equals(0)}")
    print("   -> finite at r = 2M (coordinate singularity),")
    print("      divergent at r = 0 (true curvature singularity).")
    print("-" * 56)


if __name__ == "__main__":
    _example_9_schwarzschild()
