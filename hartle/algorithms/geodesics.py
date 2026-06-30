"""Numerical geodesic integration (the GR analog of ``curtis/appendix_c``:
build a right-hand side, hand it to SciPy's ``solve_ivp``, and provide a
conserved-quantity monitor as a built-in correctness check).

The geodesic equation (Hartle Eq. 8.15) is

    d u^a / d(lam) = - Gamma^a_{bc} u^b u^c,    d x^a / d(lam) = u^a,

a first-order system in ``y = [x^0..x^{n-1}, u^0..u^{n-1}]``. We read the
Christoffel symbols from a :class:`~hartle.algorithms.spacetime.Spacetime`,
``lambdify`` the accelerations to fast NumPy callables, and integrate. The
norm ``u . u`` (= -1 for timelike, 0 for null) is conserved along any geodesic
and is checked with :func:`norm_along`.
"""

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp


def geodesic_rhs(st, param_values=None):
    """Return ``f(lam, y)`` for the first-order geodesic system of ``st``.

    ``param_values`` is a name-keyed dict of numeric values for ``st.params``
    (e.g. ``{"M": 1.0}``); coordinates and 4-velocity are the dynamical state.
    """
    n = st.dim
    G = st.christoffel()
    x = st.coords
    u = sp.symbols(f"u0:{n}", real=True)
    acc = [-sum(G[a][b][c] * u[b] * u[c] for b in range(n) for c in range(n))
           for a in range(n)]
    param_syms = list(st.params.values())
    f_acc = sp.lambdify(list(x) + list(u) + param_syms, acc, "numpy")

    pv = param_values or {}
    pvals = [float(pv[name]) for name in st.params]

    def rhs(lam, y):
        xv, uv = y[:n], y[n:]
        a = f_acc(*xv, *uv, *pvals)
        return np.concatenate([uv, np.asarray(a, dtype=float)])

    return rhs


def integrate(st, x0, u0, lam_span, param_values=None, n_eval=400,
              rtol=1e-9, atol=1e-9, **kw):
    """Integrate a geodesic of ``st`` from initial position ``x0`` and
    4-velocity ``u0`` over the affine-parameter interval ``lam_span``.

    Returns the SciPy ``OdeResult`` (``sol.t``, ``sol.y`` with rows
    ``[x^0..x^{n-1}, u^0..u^{n-1}]``).
    """
    n = st.dim
    rhs = geodesic_rhs(st, param_values)
    y0 = np.concatenate([np.asarray(x0, float), np.asarray(u0, float)])
    t_eval = np.linspace(lam_span[0], lam_span[1], n_eval)
    return solve_ivp(rhs, lam_span, y0, t_eval=t_eval, rtol=rtol, atol=atol, **kw)


def norm_along(st, sol_y, param_values=None):
    """Evaluate ``g_{ab} u^a u^b`` at each sample of a solution ``sol.y``.

    For a geodesic this is constant (-1 timelike, 0 null, +const spacelike);
    its drift is the integrator's correctness check.
    """
    n = st.dim
    param_syms = list(st.params.values())
    gfun = sp.lambdify(list(st.coords) + param_syms, st.g, "numpy")
    pv = param_values or {}
    pvals = [float(pv[name]) for name in st.params]

    norms = []
    for k in range(sol_y.shape[1]):
        xv, uv = sol_y[:n, k], sol_y[n:, k]
        gmat = np.asarray(gfun(*xv, *pvals), dtype=float)
        norms.append(float(uv @ gmat @ uv))
    return np.asarray(norms)
