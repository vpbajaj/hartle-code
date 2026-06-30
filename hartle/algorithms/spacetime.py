"""Symbolic spacetime geometry — the shared core (the GR analog of
``curtis/algorithms/stumpff.py``: a primitive everything else builds on).

Given a coordinate chart and a metric tensor ``g_{ab}``, compute — symbolically
with SymPy, memoized on the object — the inverse metric, the Christoffel symbols,
the Riemann / Ricci / Einstein tensors, the Ricci scalar, and the Kretschmann
scalar. This is the open-source equivalent of the *Mathematica* programs Hartle
ships; results are meant to be read straight against **Appendix B**.

Conventions (Hartle): signature (-,+,+,+), geometrized units ``G = c = 1``,

    Gamma^a_{bc} = 1/2 g^{ad} ( d_b g_{dc} + d_c g_{db} - d_d g_{bc} )
    R^a_{bcd}    = d_c Gamma^a_{bd} - d_d Gamma^a_{bc}
                   + Gamma^a_{ce} Gamma^e_{bd} - Gamma^a_{de} Gamma^e_{bc}
    R_{bd} = R^a_{bad},   R = g^{bd} R_{bd},   G_{ab} = R_{ab} - 1/2 R g_{ab}

**Single source of truth for symbols.** The coordinate and parameter symbols are
created *once*, by the constructors in :mod:`hartle.algorithms.metrics`, and
exposed here as ``.coords`` (a tuple) and ``.params`` (a name-keyed dict). Always
import those symbols; never re-create them with ``sympy.symbols`` using different
assumptions. SymPy treats ``Symbol('r', positive=True)`` and ``Symbol('r')`` as
*different* symbols, so a re-declared symbol makes ``lhs - rhs`` fail to collapse
and ``.equals(0)`` silently return ``False``.
"""

import sympy as sp


class Spacetime:
    """A metric on a coordinate chart, with its derived curvature tensors.

    Parameters
    ----------
    coords : sequence of sympy.Symbol
        The coordinate symbols, time first (e.g. ``(t, r, theta, phi)``).
    metric : sympy matrix-like
        The covariant metric ``g_{ab}`` as an ``n x n`` matrix.
    params : dict, optional
        Free parameters as ``{name: sympy.Symbol}`` (e.g. ``{"M": M}``; Kerr
        returns ``{"M": M, "a": a}``). Keyed by name so multi-parameter metrics
        stay unambiguous.
    name : str, optional
        A human-readable label.
    """

    def __init__(self, coords, metric, params=None, name=None):
        self.coords = tuple(coords)
        self.g = sp.ImmutableMatrix(metric)
        self.params = dict(params or {})
        self.name = name
        self.dim = len(self.coords)
        self._cache = {}

    def __repr__(self):
        return f"Spacetime(name={self.name!r}, dim={self.dim}, coords={self.coords})"

    def _memo(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    # ------------------------------------------------------------------ metric
    def inverse_metric(self):
        """The contravariant metric ``g^{ab}`` (simplified)."""
        return self._memo("ginv", lambda: sp.simplify(self.g.inv()))

    # ------------------------------------------------------------ connection
    def christoffel(self):
        """Christoffel symbols as a nested list: ``G[a][b][c] = Gamma^a_{bc}``."""

        def build():
            n, g, gi, x = self.dim, self.g, self.inverse_metric(), self.coords
            G = [[[sp.Integer(0)] * n for _ in range(n)] for _ in range(n)]
            for a in range(n):
                for b in range(n):
                    for c in range(b, n):          # symmetric in (b, c)
                        expr = sum(
                            gi[a, d] * (sp.diff(g[d, c], x[b])
                                        + sp.diff(g[d, b], x[c])
                                        - sp.diff(g[b, c], x[d]))
                            for d in range(n)
                        )
                        val = sp.simplify(expr / 2)
                        G[a][b][c] = val
                        G[a][c][b] = val
            return G

        return self._memo("christoffel", build)

    # -------------------------------------------------------------- curvature
    def riemann(self):
        """Riemann tensor (one index up): ``R[a][b][c][d] = R^a_{bcd}``."""

        def build():
            n, G, x = self.dim, self.christoffel(), self.coords
            R = [[[[sp.Integer(0)] * n for _ in range(n)]
                  for _ in range(n)] for _ in range(n)]
            for a in range(n):
                for b in range(n):
                    for c in range(n):
                        for d in range(n):
                            term = sp.diff(G[a][b][d], x[c]) - sp.diff(G[a][b][c], x[d])
                            term += sum(G[a][c][e] * G[e][b][d]
                                        - G[a][d][e] * G[e][b][c]
                                        for e in range(n))
                            R[a][b][c][d] = sp.simplify(term)
            return R

        return self._memo("riemann", build)

    def ricci(self):
        """Ricci tensor ``R_{bd} = R^a_{bad}`` as an immutable matrix."""

        def build():
            n, R = self.dim, self.riemann()
            ric = sp.zeros(n, n)
            for b in range(n):
                for d in range(n):
                    ric[b, d] = sp.simplify(sum(R[a][b][a][d] for a in range(n)))
            return sp.ImmutableMatrix(ric)

        return self._memo("ricci", build)

    def ricci_scalar(self):
        """Ricci scalar ``R = g^{bd} R_{bd}``."""

        def build():
            gi, ric, n = self.inverse_metric(), self.ricci(), self.dim
            return sp.simplify(sum(gi[b, d] * ric[b, d]
                                   for b in range(n) for d in range(n)))

        return self._memo("ricci_scalar", build)

    def einstein(self):
        """Einstein tensor ``G_{ab} = R_{ab} - 1/2 R g_{ab}``."""

        def build():
            ric, R, g = self.ricci(), self.ricci_scalar(), self.g
            return sp.ImmutableMatrix(sp.simplify(ric - R * g / 2))

        return self._memo("einstein", build)

    def kretschmann(self):
        """Kretschmann scalar ``K = R_{abcd} R^{abcd}``.

        Distinguishes real curvature singularities from coordinate ones
        (e.g. Schwarzschild gives ``48 M^2 / r^6`` — finite at ``r = 2M``,
        divergent at ``r = 0``). Heavy for non-diagonal metrics (Kerr); mark
        such tests ``@pytest.mark.slow``.
        """

        def build():
            n, Rud, g, gi = self.dim, self.riemann(), self.g, self.inverse_metric()
            # Fully lower: R_{abcd} = g_{ae} R^e_{bcd}.
            Rl = [[[[sum(g[a, e] * Rud[e][b][c][d] for e in range(n))
                     for d in range(n)] for c in range(n)]
                   for b in range(n)] for a in range(n)]
            # Raise one index at a time (O(n^5) each) to get R^{abcd}.
            R1 = _raise_index(Rl, gi, 0, n)
            R2 = _raise_index(R1, gi, 1, n)
            R3 = _raise_index(R2, gi, 2, n)
            Ru = _raise_index(R3, gi, 3, n)
            total = sum(Rl[a][b][c][d] * Ru[a][b][c][d]
                        for a in range(n) for b in range(n)
                        for c in range(n) for d in range(n))
            return sp.simplify(total)

        return self._memo("kretschmann", build)

    # ------------------------------------------------------------- shortcuts
    def is_vacuum(self):
        """True if the metric solves the vacuum Einstein equation (R_{ab}=0)."""
        return bool(self.ricci().applyfunc(sp.simplify).is_zero_matrix)


def _raise_index(T, gi, axis, n):
    """Raise the ``axis``-th index of a rank-4 tensor ``T`` with inverse metric."""
    U = [[[[sp.Integer(0)] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    idx = (a, b, c, d)
                    s = sp.Integer(0)
                    for m in range(n):
                        src = list(idx)
                        src[axis] = m
                        s += gi[idx[axis], m] * T[src[0]][src[1]][src[2]][src[3]]
                    U[a][b][c][d] = s
    return U
