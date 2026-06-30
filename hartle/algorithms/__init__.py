"""Reference implementations for Hartle's computable results, one module per
result (mirrors ``curtis/algorithms``).

Shared primitives — the symbolic core (:mod:`hartle.algorithms.spacetime`), the
metric library (:mod:`hartle.algorithms.metrics`), the geodesic integrator
(:mod:`hartle.algorithms.geodesics`), and the Schwarzschild orbit helpers
(:mod:`hartle.algorithms.schwarzschild_orbits`) — are imported by the per-result
``chNN_*`` modules, the same way the Curtis algorithms import ``stumpff``.
"""
