# Hartle GR — a study layer for the `curtis-codes` repo
### Mapping *Gravity* (Hartle) onto your existing learn-by-implementing system

This roadmap **mirrors the Curtis system you already built**, so the GR work feels like the same repo: same package/notebook/test split, same notebook template, same "implement-it-then-assert-against-the-book" pedagogy, and the same **strict 1 notebook : 1 module : 1 test** rule.

> **Revision notes (from review).** Pulled module granularity back to per-result (was per-chapter) to keep 1:1 and `python -m` unambiguous; fixed the SymPy test oracles (`is_zero_matrix` is three-valued; use `.equals(0)`); added SymPy perf/oracle conventions (assumptions, memoize, `@pytest.mark.slow`, pin); flagged the plunge coordinate trap (integrate in proper time); added the missing Ch 10, Ch 11, and §12.2 collapse notebooks plus an auditable coverage map; fixed numbering (prefix = primary chapter; `sr` is §4). **Layout:** all answer-key/helper `.py` modules live in `hartle/algorithms/` (mirrors `curtis/algorithms/`); `constants.py` stays at the package root.

---

## 1. The pattern we're copying (from `curtis/`)

| Curtis (existing) | Hartle GR (new) |
|---|---|
| `curtis/` — faithful answer-key package, stdlib+NumPy, each module runnable via `python -m …` and prints its worked example | `hartle/` — answer-key package; each module runnable, prints the Hartle worked example it reproduces |
| `curtis/constants.py` — Appendix A data (μ, radii, SOI) | `hartle/constants.py` — geometrized units (G=c=1), M⊙=1.477 km, conversions |
| `curtis/algorithms/alg_X_Y.py` — **one module per numbered Algorithm** | `hartle/algorithms/chNN_*.py` — **one module per computable result** (a worked Example, a Figure, or a derived quantity) |
| `curtis/algorithms/stumpff.py`, `lagrange_coefficients.py` — shared primitives imported by many algorithms | `hartle/algorithms/spacetime.py`, `metrics.py`, `geodesics.py`, `schwarzschild_orbits.py` — shared primitives (symbolic core, integrator, canonical V_eff) imported by many result modules |
| `curtis/appendix_c/` — `solve_ivp` integration + reproduces Figs 2.5/2.6 | `hartle/algorithms/geodesics.py` + result modules — `solve_ivp` + reproduce Figs 9.2–9.4, etc. |
| `notebooks/alg_X_Y.ipynb` (+ `alg_3_x_*.ipynb` helper notebooks) | `notebooks/hartle_NN_*.ipynb` (+ `hartle_NNx_*.ipynb` core/helper notebooks) |
| `notebooks/orbital_elements.py` — Plotly 3-D geometry | `notebooks/spacetime_viz.py` — Plotly 3-D: embedding diagrams, light cones, horizons, ergosphere |
| `tests/test_algorithms.py` — `pytest.approx` vs the book's printed numbers | `tests/test_hartle.py` — numeric asserts vs Hartle Examples **+** symbolic checks vs Appendix B |

**The 1:1 rule, restored.** Every *result* notebook has exactly one result module and one test. Shared infrastructure (`spacetime.py`, `metrics.py`, `geodesics.py`, `schwarzschild_orbits.py`, plus `constants.py`) is the **helper layer** — the GR analog of `stumpff`/`lagrange_coefficients`/`constants` — and is introduced by its own `_x_`-marked core notebooks, exactly like Curtis's `alg_3_x_stumpff.ipynb` and `alg_3_x_lagrange_fg.ipynb`.

### The one justified deviation: SymPy

Curtis is NumPy-only because orbital mechanics is arithmetic. GR is calculus on a metric, so `hartle/algorithms/spacetime.py` adds a **small, transparent symbolic core** built on **SymPy** — kept deliberately readable and eyeball-able against Appendix B, *not* a grand tensor framework. It is the open-source equivalent of the *Mathematica* programs Hartle ships (whose results he tabulates in **Appendix B**, our oracle). Numerics still use SciPy/NumPy exactly like `appendix_c`.

**SymPy conventions (these matter for correctness and speed):**
- **Assumptions up front:** declare coordinates `real=True` and radii `positive=True`. This both speeds simplification and avoids branch-cut nonsense.
- **Single source of truth for symbols.** Coordinate/parameter symbols are created **once** (in `metrics.py`/`Spacetime`) and exposed via `st.coords` and `st.params`; tests and result modules import *those*, never re-`symbols()` them. Since `Symbol('r', positive=True)`, `Symbol('r', real=True)` and `Symbol('r')` are distinct and never compare equal, re-declaring a symbol with different assumptions makes `lhs - rhs` fail to collapse and `.equals(0)` silently return `False`. Adopting "assumptions up front" makes this rule mandatory, not optional.
- **Memoize** `g^{ab}`, Γ, Riemann, Ricci, Einstein on the `Spacetime` object — compute once. Schwarzschild is cheap; full **Kerr** `simplify` can balloon, so cache and don't re-derive.
- **Oracle = `.equals(0)`, not `== 0`.** `sympy.simplify(lhs-rhs) == 0` gives false negatives; `expr.equals(0)` samples numerically and tries harder (at some speed cost). For "is this matrix zero," simplify first — `R.applyfunc(sympy.simplify).is_zero_matrix` — because `is_zero_matrix` is three-valued and returns `None` on an unsimplified-but-zero matrix.
- **Mark heavy symbolic tests `@pytest.mark.slow`** (Kerr especially) so CI isn't hostage to them.
- **Pin** sympy to an exact version (e.g. `sympy==1.13.3`), since symbolic-equality results shift across releases.

`requirements.txt` gains one pinned line. (`plotly`, `jupyterlab` already present.)

---

## 2. Proposed new files

```
curtis-codes/
  hartle/                              NEW answer-key package (mirrors curtis/)
    __init__.py
    constants.py                       geometrized units, M_sun, conversions (App. A) — at root, like curtis/constants.py
    algorithms/                        ALL answer-key + helper modules (mirrors curtis/algorithms/)
      __init__.py
      spacetime.py                     shared core: metric -> g^{ab}, Γ, Riemann, Ricci, Einstein, Kretschmann (memoized); exposes .coords/.params
      metrics.py                       shared library: minkowski, sphere2, schwarzschild, kerr, frw, wormhole, ...  (the single source of coordinate symbols)
      geodesics.py                     shared: symbolic geodesic eqs -> lambdify -> solve_ivp; conserved-qty monitors
      schwarzschild_orbits.py          shared primitive: effective_potential, isco_radius, photon_sphere  (canonical V_eff; imported by ch09_*)
      ch02_sphere.py                   great circles on S²; Ex 8.5 wormhole Δτ
      ch08_geodesics.py                Ex 8.1–8.4 (Christoffels from the Lagrangian)
      ch09_schwarzschild.py            vacuum (Ricci=0) + Kretschmann 48M²/r⁶ worked example  (uses metrics.schwarzschild(); ≠ the constructor)
      ch09_precession.py               imports schwarzschild_orbits; Mercury 43″
      ch09_light.py                    imports schwarzschild_orbits; deflection 4M/b
      ch09_plunge.py                   radial infall r(τ); integrates in PROPER TIME
      ch10_ppn.py                      PPN γ, β; solar-system tests
      ch11_lensing.py                  lens equation, Einstein ring
      ch11_accretion.py                ISCO binding-energy efficiency
      ch12_collapse.py                 Oppenheimer–Snyder collapse (§12.2)
      ch12_kruskal.py                  Eddington–Finkelstein / Kruskal (§12.3)
      ch13_astro.py  ch14_geodetic.py  ch15_kerr.py
      ch16_gw.py  ch17_observed.py  ch18_frw.py  ch19_cosmo.py
      ch20_covariant.py  ch21_curvature.py  ch22_einstein_eq.py
      ch23_quadrupole.py  ch24_tov.py
  notebooks/
    spacetime_viz.py                   NEW Plotly 3-D helper (mirrors orbital_elements.py)
    hartle_07x_spacetime.ipynb         core notebook -> builds algorithms/spacetime.py
    hartle_08x_integrator.ipynb        core notebook -> builds algorithms/geodesics.py
    hartle_NN_*.ipynb                  one study notebook per result module (see series)
  tests/
    test_hartle.py                     numeric asserts (Hartle Examples) + symbolic asserts (App. B)
```

Result modules import shared machinery **down** from the primitive layer the same way Curtis imports `stumpff` (e.g. `ch09_precession.py` does `from .schwarzschild_orbits import effective_potential`) — never sideways from another result module. Each result module still runs standalone and prints **its own** example under `python -m hartle.algorithms.ch09_precession`, so 1:1 and `-m` stay unambiguous.

---

## 3. Answer-key module conventions (copied from `curtis/`)

```python
"""Section 9.3 — Perihelion precession in Schwarzschild geometry.

Reproduces the precession of Mercury (≈43″/century). Hartle Eqs 9.28–9.34,
§10.4. Uses the effective potential from the schwarzschild_orbits primitive.
"""
import numpy as np
from .schwarzschild_orbits import effective_potential, isco_radius   # import DOWN into the primitive, like curtis/stumpff

def precession_per_orbit(a_semi, e, M):     # NumPy-style docstring, like kepler_U
    """Δφ per orbit for a bound Schwarzschild orbit (rad)."""
    ...

def _example_mercury():                      # mirrors curtis' _example_3_06()
    """Print the perihelion advance of Mercury in the book's format."""
    ...

if __name__ == "__main__":
    _example_mercury()
```

- Docstring names the **section + Example/Figure/Equation numbers** reproduced (Curtis cites `Example_3_06.m` / Eq 3.62 — same idea).
- Numerical-integration modules copy `appendix_c/threebody.py`: a `solve_ivp` wrapper + a `plot_*()` that writes the numbered figure + a `_run()` summary.
- **Book errata** get a comment + a README note, exactly as you did for Gauss (Eq 5.114) and Example 8.8.

---

## 4. Notebook template (your `alg_*.ipynb` structure, unchanged)

> **Minimum teaching standard (set by `hartle_09_schwarzschild`).** Every notebook: (1) motivates the physical question *before* computing; (2) derives the math in the open — no black-box engine call without first showing the defining formula and a worked component; (3) displays each intermediate quantity rather than asserting it; (4) ends with a *real* implement-it (a genuine piece of the math, not a wrapper) plus a verify. Notebooks may go deeper; none shallower.

1. **Title** — `# Hartle §9.3 — Perihelion precession`, with **Goal**, **Code (answer key):** `../hartle/algorithms/ch09_precession.py`, **Book:** §9.3/§10.4, **Figures/Example:** 9.4.
2. **Read first** — symbol/units table + key equations *with Hartle equation numbers* + a **footgun** (e.g. "ℓ and e are *per unit rest mass*; the orbit is fixed to θ = π/2").
3. **The picture** → 4. **Visualization cell** (matplotlib 2-D, palette `#378ADD`/`#1D9E75`/`#D85A30`/`#c2c0b6`, or a `spacetime_viz` 3-D call) → 5. **See it**.
6. **Where these equations come from** (derivation, equation numbers, boxed results) → 7. **Step by step (in code order)**.
8. **Implement-it stub** (`raise NotImplementedError`, steps as comments; answer key linked).
9. **Verify** — adapts to the result's *mode* (below).
10. **What this confirms** + **Next:**.

**Verify-by-mode** (GR isn't uniformly algorithmic, so step 9 has three flavors):

| Mode | The "answer" is | Verify step |
|---|---|---|
| **Algorithm** | a number | `assert value == pytest.approx(book_number)` — e.g. ISCO=6M, 43″, 1.75″, escape velocity, TOV mass, a(t) |
| **Symbolic** | a tensor/identity | `assert (lhs - rhs).equals(0)` against **Appendix B** — Christoffels, Riemann, Kretschmann |
| **Concept/viz** | a figure | reproduce the numbered figure **+ a property check** — null vectors stay null; Kruskal regular at 2M; +/× ring traceless |

---

## 5. The notebook series (1 notebook : 1 module : 1 test)

Grouped by build phase. Confirmed Example/Figure numbers come from the Ch 8–9 deep-read; others cite the section + standard result, to be pinned to the exact Example when built. All modules live in `hartle/algorithms/` (the path is omitted from the table for brevity).

### Phase A — symbolic core + warm-up (the MVP)
| Notebook | Hartle | Module | Verify (mode) |
|---|---|---|---|
| `hartle_07x_spacetime` | §7.1–7.3 | `spacetime.py` | diagonal-metric inverses; Minkowski Γ=0 *(symbolic)* |
| `hartle_08_geodesics` | §8.1–8.2 (+§3.5 variational) | `ch08_geodesics.py` | **Ex 8.1–8.4**: plane Γ=−r, 1/r; wormhole Eq 8.18 *(symbolic)* |
| `hartle_08x_integrator` | §8 | `geodesics.py` | conserved E, ℓ, **u·u=−1/0** along integration *(algorithm)* |
| `hartle_02_sphere` | §2, §8 | `ch02_sphere.py` | great circles; **Ex 8.5** wormhole Δτ=2R/U *(algorithm)* |

This is the analog of your Stumpff→kepler_U MVP: once the core integrates S² geodesics into great circles and reproduces Hartle's hand-computed Christoffels, the engine is trusted.

### Phase B — Schwarzschild & solar-system tests (the payoff)
| Notebook | Hartle | Module | Verify (mode) |
|---|---|---|---|
| `hartle_09_schwarzschild` | §9.1–9.2 | `ch09_schwarzschild.py` | Ricci=0; **Kretschmann 48M²/r⁶** vs App. B *(symbolic)* |
| `hartle_09x_orbits` | §9.3 | `schwarzschild_orbits.py` *(primitive)* | **Figs 9.2–9.4**; **ISCO=6M, photon sphere=3M** *(algorithm+viz)* |
| `hartle_09_precession` | §9.3, §10.4 | `ch09_precession.py` | **Mercury 43″/century** *(algorithm)* |
| `hartle_09_light` | §9.4 | `ch09_light.py` | **deflection 4M/b → 1.75″**; Shapiro delay *(algorithm)* |
| `hartle_09_plunge` | §9.3 | `ch09_plunge.py` | **Eq 9.38** r(τ) *(see footgun)*; **Ex 9.1** escape velocity *(algorithm)* |
| `hartle_10_ppn` | §10 | `ch10_ppn.py` | PPN γ, β from §9 results vs measured *(algorithm)* |
| `hartle_11_lensing` | §11.1 | `ch11_lensing.py` | lens equation; Einstein ring *(algorithm+viz)* |
| `hartle_11_accretion` | §11.2 | `ch11_accretion.py` | ISCO binding-energy efficiency (~5.7%/42%) *(algorithm)* |

The canonical effective potential lives in the `schwarzschild_orbits.py` **primitive** (`effective_potential`, `isco_radius`, `photon_sphere`); `hartle_09_precession`/`_light`/`_plunge` import **down** into it — the analog of importing `stumpff`, never sideways result-to-result. `geodesics.py` keeps only the generic integrator + conserved-quantity monitors, so there is one canonical V_eff, not two.

> **Plunge footgun.** Schwarzschild coordinates are singular at r=2M. You **cannot** integrate across the horizon in coordinate time t (t→∞ at 2M); only the proper-time solution r(τ) is smooth there. So `hartle_09_plunge` integrates in **τ** and shows the infaller crossing 2M in finite proper time — the t(r)→∞ blow-up is *the point*, motivating horizon-penetrating coordinates. Those (Eddington–Finkelstein / Kruskal) arrive in `hartle_12_kruskal`; the plunge notebook forward-references them.

### Phase C — foundations & SR (fills Part I)
| Notebook | Hartle | Module | Verify (mode) |
|---|---|---|---|
| `hartle_04_sr` | §4 | `ch04_sr.py` | boosts; time dilation; twin paradox *(algorithm+viz)* |
| `hartle_05_mechanics` | §5 | `ch05_mechanics.py` | collisions; Doppler; aberration *(algorithm)* |
| `hartle_06_gps` | §6 | `ch06_gps.py` | **GPS 38 μs/day**; Pound–Rebka redshift *(algorithm)* |
| `hartle_07_embedding` | §7.6–7.8 | `ch07_embedding.py` | proper length/area; **Flamm paraboloid** *(viz)* |

### Phase D — black holes
| Notebook | Hartle | Module | Verify (mode) |
|---|---|---|---|
| `hartle_12_collapse` | §12.2 | `ch12_collapse.py` | **Oppenheimer–Snyder** dust collapse; surface worldline → 2M *(algorithm+viz)* |
| `hartle_12_kruskal` | §12.3 | `ch12_kruskal.py` | EF/Kruskal transforms; **regular at 2M** *(symbolic+viz)* |
| `hartle_13_astro` | §13 | `ch13_astro.py` | Sgr A* mass from S-star orbit; **Hawking T=1/(8πM)** *(algorithm)* |
| `hartle_14_geodetic` | §14 | `ch14_geodetic.py` | **geodetic precession; GPB 6.6″/yr**; Lense–Thirring *(algorithm)* |
| `hartle_15_kerr` | §15 | `ch15_kerr.py` | **horizons r±=M±√(M²−a²)**; ergosphere; ISCO(a); a→0→Schwarzschild *(symbolic+viz, `@slow`)* |

### Phase E — waves, cosmology, the Einstein equation, stars
| Notebook | Hartle | Module | Verify (mode) |
|---|---|---|---|
| `hartle_16_gw` | §16 | `ch16_gw.py` | **+/× ring deformation** (traceless); detector pattern *(viz)* |
| `hartle_17_observed` | §17 | `ch17_observed.py` | Hubble diagram from data; distance ladder *(algorithm)* |
| `hartle_18_frw` | §18 | `ch18_frw.py` | Friedmann ODE; **a(t): t^{2/3}, t^{1/2}, e^{Ht}** *(algorithm)* |
| `hartle_19_cosmo` | §19 | `ch19_cosmo.py` | distance–redshift; ΛCDM fit; **age≈13.8 Gyr** *(algorithm)* |
| `hartle_20_covariant` | §20 | `ch20_covariant.py` | parallel transport; **holonomy on S² = curvature** *(symbolic+viz)* |
| `hartle_21_curvature` | §21 | `ch21_curvature.py` | geodesic deviation; Riemann vs App. B + `spacetime.py` *(symbolic)* |
| `hartle_22_einstein_eq` | §22 | `ch22_einstein_eq.py` | FRW → Friedmann; Newtonian limit → Poisson *(symbolic)* |
| `hartle_23_quadrupole` | §23 | `ch23_quadrupole.py` | quadrupole power; **Hulse–Taylor decay** *(algorithm)* |
| `hartle_24_tov` | §24 | `ch24_tov.py` | **TOV integrator**; mass–radius; max neutron-star mass *(algorithm)* |

**Phase E framing (per review).** These notebooks re-derive what Phases A–D used as a black box. The implement-it stubs reimplement the **covariant derivative / Riemann tensor by hand (SymPy)** and check the result against the already-**trusted `spacetime.py` and Appendix B** — the library itself does not change. This mirrors Hartle's "use the solutions first, derive the Einstein equation last" structure.

---

## 6. Coverage map (Ch 1–24 + appendices — auditable)

| Ch | Title | Notebook(s) / disposition |
|---|---|---|
| 1 | Gravitational Physics | *folded* into Phase-A setup (conceptual intro) |
| 2 | Geometry as Physics | `hartle_02_sphere` |
| 3 | Newtonian Physics | §3.5 variational principle *folded* into `hartle_08_geodesics`; §3.1–3.4 conceptual |
| 4 | Special Relativity | `hartle_04_sr` |
| 5 | SR Mechanics | `hartle_05_mechanics` |
| 6 | Gravity as Geometry | `hartle_06_gps` |
| 7 | Curved Spacetime | `hartle_07x_spacetime`, `hartle_07_embedding` |
| 8 | Geodesics | `hartle_08_geodesics`, `hartle_08x_integrator` |
| 9 | Geometry Outside a Spherical Star | `hartle_09_schwarzschild`, `hartle_09x_orbits` (V_eff primitive), `hartle_09_precession`, `_light`, `_plunge` |
| 10 | Solar-System Tests | `hartle_10_ppn` |
| 11 | Relativistic Gravity in Action | `hartle_11_lensing`, `hartle_11_accretion`; binary pulsars → `hartle_23_quadrupole` |
| 12 | Collapse & Black Holes | `hartle_12_collapse` (§12.2), `hartle_12_kruskal` (§12.3); §12.1 via `09`; §12.4 conceptual |
| 13 | Astrophysical Black Holes | `hartle_13_astro` |
| 14 | A Little Rotation | `hartle_14_geodetic` |
| 15 | Rotating Black Holes | `hartle_15_kerr` |
| 16 | Gravitational Waves | `hartle_16_gw` |
| 17 | The Universe Observed | `hartle_17_observed` |
| 18 | Cosmological Models | `hartle_18_frw` |
| 19 | Which Universe and Why | `hartle_19_cosmo` |
| 20 | A Little More Math | `hartle_20_covariant` |
| 21 | Curvature & the Einstein Equation | `hartle_21_curvature` |
| 22 | The Source of Curvature | `hartle_22_einstein_eq` |
| 23 | Gravitational-Wave Emission | `hartle_23_quadrupole` |
| 24 | Relativistic Stars | `hartle_24_tov` |
| App A | Units | `hartle/constants.py` |
| App B | Curvature Quantities | the symbolic test oracle in `tests/test_hartle.py` |

Conscious skips: §12.4 (nonspherical collapse) and §3.1–3.4 are discursive with no clean computable target; called out rather than silently dropped.

---

## 7. Verification (mirrors `tests/test_algorithms.py`)

`tests/test_hartle.py`, one test per result, same `pytest.approx` style — with the SymPy fixes baked in:

```python
import sympy, pytest
from hartle.algorithms.metrics import schwarzschild

# --- §9.3: ISCO (Example/Fig 9.4) ---  numeric
def test_isco():
    from hartle.algorithms.schwarzschild_orbits import isco_radius
    assert isco_radius(M=1.0) == pytest.approx(6.0)

# --- App. B: Schwarzschild is Ricci-flat ---  symbolic
def test_schwarzschild_vacuum():
    R = schwarzschild().ricci()
    assert R.applyfunc(sympy.simplify).is_zero_matrix     # not R.is_zero_matrix (3-valued -> None)

# --- App. B: Kretschmann = 48 M^2 / r^6 ---  symbolic, heavy
@pytest.mark.slow
def test_kretschmann():
    st = schwarzschild()
    r, M = st.coords[1], st.params["M"]                    # single source of truth: the SAME symbols the metric used
    assert (st.kretschmann() - 48*M**2/r**6).equals(0)     # .equals tries harder than == 0
```

Three layers, all as tests: **numeric** vs Hartle Examples; **symbolic** vs Appendix B (with `@pytest.mark.slow` on Kerr-class derivations); **conservation** monitors (E, ℓ, u·u along every integrated geodesic), the analog of the COM/momentum checks in `test_appendix_c.py`.

---

## 8. Build order

1. **Phase A** — symbolic core + S² great circles (trust the engine).
2. **Phase B** — Schwarzschild orbits/precession/light + solar-system tests (the visual payoff; Figs 9.2–9.4).
3. **Phases C–E** — breadth in roughly book order; Phase E opens the black box and checks it against the trusted core + Appendix B.

---

## 9. Resolved decisions
- **Module granularity & location:** per result (per worked Example/figure), not per chapter → strict 1:1, unambiguous `python -m`. **All `.py` modules live in `hartle/algorithms/`** (mirrors `curtis/algorithms/`); `constants.py` sits at the package root, exactly like `curtis/constants.py`.
- **Notebook location/naming:** flat `notebooks/hartle_NN_*.ipynb`, **prefix = primary chapter**; `_x_` marks core/helper notebooks (mirrors `alg_3_x_*`). (Move to `notebooks/hartle/` only if the flat folder gets unwieldy.)
- **SymPy:** added and **pinned**; assumptions + memoization + `.equals(0)` oracle + `@pytest.mark.slow` on heavy symbolic tests.
- **Integration:** shared `astronomy` venv; extend the existing README (with an errata section) and pytest suite; Hartle PDF gitignored (copyright), like the Curtis PDF.
