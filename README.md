# Hartle GR — a computational study layer

Reference implementations ("answer keys") and learn-by-implementing notebooks for

> James B. Hartle, *Gravity: An Introduction to Einstein's General Relativity*.

It mirrors the structure and pedagogy of the companion **Curtis** orbital-mechanics
repo: a faithful `hartle/` package whose modules each reproduce a worked Example,
Figure, or Appendix result of the book; a `notebooks/` teaching layer; and a
`tests/` suite that checks every result against the book — numerically against
Hartle's worked examples, and symbolically against the curvature quantities in
**Appendix B**.

Unlike Curtis (NumPy-only arithmetic), GR is calculus on a metric, so the core
adds **SymPy**: `hartle/algorithms/spacetime.py` turns any metric into its
Christoffel symbols and curvature tensors — the open-source equivalent of the
*Mathematica* programs Hartle ships. Every notebook is **hybrid**: symbolic
derivations (SymPy) alongside numerical integration and visualization (NumPy /
SciPy / Matplotlib), with interactive `ipywidgets` explorers.

## How each notebook is built

Every study notebook follows the same arc, so once you've done one you know them all:

1. **Motivate** — why the result matters, and the physical intuition behind it.
2. **Derive — twice.** Each key result is worked out in step-by-step LaTeX prose *and*
   re-derived in a **SymPy cell that runs and checks itself** (e.g. linearize the Einstein
   equation to a wave equation, solve the vacuum equation to get Schwarzschild, perturb the
   orbit equation to Mercury's 43″).
3. **See it / explore it** — figures and interactive sliders (the ring of test masses, the
   expansion history of the universe, the mass–radius curve of a neutron star, …).
4. **Implement it** — a function stub raising `NotImplementedError` for you to fill in.
5. **Verify** — assertions that check your implementation against the book's numbers and the
   symbolic answer key.

The matching module in `hartle/algorithms/` is the **answer key**: run it with `python -m`
to print its worked example, and the `tests/` suite asserts it against Hartle.

## The series (26 notebooks)

### Special relativity → the equivalence principle (§4–7)
| Notebook | § | Answer key | What it builds |
|---|---|---|---|
| `hartle_04_sr` | 4 | `ch04_sr` | Lorentz boosts from interval invariance, the light cone, time dilation & length contraction; η as the seed of GR |
| `hartle_05_mechanics` | 5 | `ch05_mechanics` | Four-momentum, the mass shell $E^2=p^2+m^2$, $E=mc^2$, relativistic collisions, the antiproton threshold |
| `hartle_06_gps` | 6 | `ch06_gps` | The equivalence principle (elevator), gravitational redshift, and why GPS needs $+38\,\mu$s/day |
| `hartle_07_embedding` | 7 | `ch07_embedding` | Proper distance, the areal radius, and the Flamm-paraboloid picture of curved space |

### The geometry toolkit (§2, 7, 8)
| Notebook | § | Answer key | What it builds |
|---|---|---|---|
| `hartle_02_sphere` | 2, 8 | `ch02_sphere` | The 2-sphere as a first curved space: Christoffels, great-circle geodesics, parallel-transport holonomy |
| `hartle_07x_spacetime` | 7 | `spacetime` | The symbolic engine: metric → Christoffel → Riemann → Ricci → Einstein → Kretschmann |
| `hartle_08_geodesics` | 8 | `ch08_geodesics` | The geodesic equation from extremal proper time; Christoffels read off a Lagrangian (Noether) |
| `hartle_08x_integrator` | 8 | `geodesics` | Integrating geodesics numerically (`solve_ivp`), with $u\cdot u$ as a conserved-norm monitor |

### Schwarzschild & the classic tests (§9–11)
| Notebook | § | Answer key | What it builds |
|---|---|---|---|
| `hartle_09_schwarzschild` | 9 | `ch09_schwarzschild` | The Schwarzschild curvature, vacuum ($R_{ab}=0$), the $r=0$ singularity; derived *from* the vacuum equation |
| `hartle_09x_orbits` | 9 | `schwarzschild_orbits` | Conserved $E,L$ from Killing vectors; the effective potential; ISCO $=6M$, photon sphere $=3M$ |
| `hartle_09_precession` | 9 | `ch09_precession` | The perihelion advance $6\pi M/L^2$ → Mercury's $43''$/century |
| `hartle_09_light` | 9 | `ch09_light` | Light bending $4M/b$ → $1.75''$ at the Sun; the Shapiro delay |
| `hartle_09_plunge` | 9 | `ch09_plunge` | Radial infall: finite proper time vs the infinite coordinate time at the horizon |
| `hartle_10_ppn` | 10 | `ch10_ppn` | Solar-system tests and the PPN parameters; GR is $\gamma=\beta=1$ (Cassini) |
| `hartle_11_lensing` | 11 | `ch11_lensing` | Gravitational lensing: the lens equation, Einstein radius, the two images |
| `hartle_11_accretion` | 11 | `ch11_accretion` | Accretion efficiency $1-\sqrt{8/9}=5.7\%$ from the ISCO binding energy |

### Black holes (§12–15)
| Notebook | § | Answer key | What it builds |
|---|---|---|---|
| `hartle_12_kruskal` | 12 | `ch12_kruskal` | Kruskal / Eddington–Finkelstein coordinates: the horizon as a regular surface |
| `hartle_12_collapse` | 12 | `ch12_collapse` | Oppenheimer–Snyder collapse: the cycloid and the "frozen star" redshift |
| `hartle_13_astro` | 13 | `ch13_astro` | Weighing black holes (Sgr A*), Hawking temperature, evaporation $t\propto M^3$ |
| `hartle_14_geodetic` | 14 | `ch14_geodetic` | Geodetic precession (Gravity Probe B) and frame dragging, via parallel transport |
| `hartle_15_kerr` | 15 | `ch15_kerr` | The Kerr black hole: horizons, the ergosphere, spin, and the ISCO |

### The field equation: waves, sources, the cosmos, stars (§16–24)
| Notebook | § | Answer key | What it builds |
|---|---|---|---|
| `hartle_16_gw` | 16 | `ch16_gw` | Gravitational waves: linearization, the two polarizations, the ring of test masses, LIGO strains |
| `hartle_20_einstein` | 20–22 | `ch20_einstein` | $G_{\mu\nu}=8\pi T_{\mu\nu}$: the contracted Bianchi identity, the Newtonian limit, why pressure gravitates |
| `hartle_18_cosmology` | 17–19 | `ch18_cosmology` | FRW cosmology: the Friedmann equations, expansion, density eras, dark-energy acceleration |
| `hartle_24_tov` | 24 | `ch24_tov` | Relativistic stars: the TOV equation, the maximum mass, the Buchdahl bound |
| `hartle_23_gwemission` | 23 | `ch23_gwemission` | GW emission: the quadrupole luminosity and the Hulse–Taylor binary's orbital decay |

> **Reading vs. build order.** The table is in *reading* order (book chapters). The engine
> was *built* in dependency order — the symbolic core (`07x`, `08`, `02`) first, then
> Schwarzschild, then black holes, then the field equation — because later results reuse
> earlier machinery. Each notebook's header lists what it **builds on** and what comes
> **next**.

## Layout

```
hartle/
  constants.py              Appendix A: geometrized units (G=c=1), M_sun, conversions
  algorithms/
    spacetime.py            metric -> g^{ab}, Christoffel, Riemann, Ricci, Einstein, Kretschmann
    metrics.py              minkowski, plane_polar, sphere2, schwarzschild, wormhole
    geodesics.py            geodesic eqs -> solve_ivp; u.u conservation monitor
    schwarzschild_orbits.py effective potential, ISCO=6M, photon sphere=3M
    ch04_sr.py … ch24_tov.py   one result module per notebook (the answer keys)
notebooks/                  26 study notebooks (the teaching layer)
tests/test_hartle.py        63 asserts vs Hartle's Examples + Appendix B
ROADMAP.md                  the full plan: all 24 chapters mapped to notebooks
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
# Print any module's worked example (the answer key):
python -m hartle.algorithms.ch16_gw
python -m hartle.algorithms.ch24_tov

# Open the study notebooks:
jupyter lab notebooks/

# Run the tests (fast subset, then everything incl. heavy Kerr symbolics):
python -m pytest -q -m "not slow"
python -m pytest -q
```

## Conventions

Hartle's signature **(−,+,+,+)** and **geometrized units G = c = 1** throughout (SI is used
only where a real number is the point — GPS, Hawking temperature, GW strains, cosmology).
Coordinate/parameter symbols are created once by the `metrics.py` constructors and exposed
via `Spacetime.coords` / `.params`; import those rather than re-declaring symbols, since
SymPy treats `Symbol('r', positive=True)` and `Symbol('r')` as different symbols, which
silently breaks `.equals(0)` curvature checks. `sympy` is pinned (symbolic-equality results
can shift across releases); heavy Kerr symbolics are marked `@pytest.mark.slow`.

## Status

**Complete.** 26 notebooks · 27 algorithm modules · 63 tests passing. Every notebook builds
and runs end to end; every result is derived in worked prose, re-derived symbolically, and
asserted against the book. See `ROADMAP.md` for the original chapter-by-chapter plan.
