"""Verify the ``hartle`` algorithms against Hartle's worked results and the
curvature quantities tabulated in Appendix B.

Mirrors ``curtis/tests/test_algorithms.py``: numeric asserts against the book's
numbers, plus symbolic asserts against Appendix B. Symbol comparisons use the
*single source of truth* rule - pull ``r``, ``M`` etc. from the metric object
(``st.coords``, ``st.params``) so the test's symbols are assumption-identical to
the metric's (otherwise ``.equals(0)`` silently fails).

Run the fast subset with::

    python -m pytest tests/ -q -m "not slow"
"""

import numpy as np
import sympy as sp
import pytest

from hartle.algorithms.metrics import (
    minkowski, plane_polar, sphere2, schwarzschild, wormhole,
)
from hartle.algorithms.schwarzschild_orbits import (
    effective_potential, isco_radius, photon_sphere, circular_orbit_radii,
)
from hartle.algorithms.geodesics import integrate, norm_along


# --- sanity: Minkowski is flat --------------------------------------------
def test_minkowski_flat():
    st = minkowski()
    assert st.ricci().is_zero_matrix
    assert st.kretschmann() == 0


# --- §8 / Ex 8.1, 8.3: the plane in polar coordinates (Eq. 8.17) ----------
def test_plane_polar_christoffel():
    st = plane_polar()
    r = st.coords[0]
    G = st.christoffel()
    assert sp.simplify(G[0][1][1] + r) == 0        # Gamma^r_phiphi = -r
    assert sp.simplify(G[1][0][1] - 1 / r) == 0    # Gamma^phi_rphi = 1/r


# --- §2: 2-sphere Christoffels --------------------------------------------
def test_sphere_christoffel():
    st = sphere2()
    th = st.coords[0]
    G = st.christoffel()
    assert sp.simplify(G[0][1][1] + sp.sin(th) * sp.cos(th)) == 0   # Gamma^th_phiphi
    assert sp.simplify(G[1][0][1] - sp.cot(th)) == 0                # Gamma^phi_thphi


# --- Ex 8.2, 8.4: wormhole Christoffels (Eq. 8.18) ------------------------
def test_wormhole_christoffel():
    st = wormhole()
    r, b = st.coords[1], st.params["b"]
    G = st.christoffel()
    assert sp.simplify(G[1][2][2] + r) == 0                     # Gamma^r_thth = -r
    assert sp.simplify(G[2][1][2] - r / (b**2 + r**2)) == 0     # Gamma^th_rth
    assert sp.simplify(G[3][2][3] - sp.cot(st.coords[2])) == 0  # Gamma^phi_thphi = cot th


# --- App. B: Schwarzschild solves the vacuum Einstein equation ------------
def test_schwarzschild_vacuum():
    R = schwarzschild().ricci()
    assert R.applyfunc(sp.simplify).is_zero_matrix      # not R.is_zero_matrix (3-valued)


# --- App. B: Kretschmann = 48 M^2 / r^6 (heavy symbolic) ------------------
@pytest.mark.slow
def test_kretschmann():
    st = schwarzschild()
    r, M = st.coords[1], st.params["M"]                 # single source of truth
    assert (st.kretschmann() - 48 * M**2 / r**6).equals(0)


# --- §9.3 / §9.4: ISCO and photon sphere ----------------------------------
def test_isco_and_photon_sphere():
    assert isco_radius(M=1.0) == pytest.approx(6.0)
    assert photon_sphere(M=1.0) == pytest.approx(3.0)


# --- §9.3: circular-orbit radii (Eq. 9.34) --------------------------------
def test_circular_orbits_and_isco():
    # ell/M = sqrt(12): the stable and unstable orbits merge at the ISCO = 6M.
    r_out, r_in = circular_orbit_radii(np.sqrt(12.0), M=1.0)
    assert r_out == pytest.approx(6.0)
    assert r_in == pytest.approx(6.0)
    # ell = 4M: outer stable orbit at 12M, inner unstable orbit at 4M.
    r_out, r_in = circular_orbit_radii(4.0, M=1.0)
    assert r_out == pytest.approx(12.0)
    assert r_in == pytest.approx(4.0)
    # below sqrt(12) M there are no circular orbits.
    assert circular_orbit_radii(3.0, M=1.0) is None


# --- §9.3: V_eff minimum coincides with the outer circular orbit ----------
def test_veff_minimum_matches_circular_orbit():
    from scipy.optimize import minimize_scalar
    r_out, _ = circular_orbit_radii(4.0, M=1.0)
    res = minimize_scalar(effective_potential, bounds=(6.0, 40.0),
                          args=(4.0, 1.0), method="bounded")
    assert res.x == pytest.approx(r_out, rel=1e-3)


# --- §8.2: u . u is conserved along a geodesic (the integrator's check) ----
def test_geodesic_conservation_sphere():
    st = sphere2()
    sol = integrate(st, [np.pi / 3, 0.0], [0.25, 0.9], (0.0, 6.0),
                    param_values={"a": 1.0}, n_eval=300)
    norm = norm_along(st, sol.y, param_values={"a": 1.0})
    assert np.allclose(norm, norm[0], rtol=1e-5, atol=1e-6)


# --- Ex 8.5: wormhole travel time, Delta tau = 2R/U -----------------------
def test_wormhole_traveltime():
    R, U = 10.0, 0.5
    st = wormhole()
    u_t = np.sqrt(1.0 + U**2)                          # u.u = -1, radial
    sol = integrate(st, [0.0, R, np.pi / 2, 0.0], [u_t, -U, 0.0, 0.0],
                    (0.0, 2 * R / U), param_values={"b": 1.0}, n_eval=200)
    assert sol.y[1, -1] == pytest.approx(-R, abs=1e-2)   # reaches r = -R


# --- §9.3 / §10.4: perihelion precession ----------------------------------
def test_precession_mercury():
    from hartle.algorithms.ch09_precession import precession_arcsec_per_century
    # GR contribution to Mercury's perihelion advance: the historic ~43"/century.
    val = precession_arcsec_per_century(5.7909e7, 0.205630, 1.476625, 87.9691)
    assert val == pytest.approx(43.0, abs=0.5)


@pytest.mark.slow
def test_precession_weak_field():
    from hartle.algorithms.ch09_precession import integrate_orbit, measure_precession
    # an integrated weak-field orbit matches the leading-order law 6 pi M / p
    phi, r = integrate_orbit(500.0, 0.2, M=1.0, n_orbits=8, n=40000)
    p_meas = 2 * r.min() * r.max() / (r.min() + r.max())
    assert measure_precession(phi, r) == pytest.approx(6 * np.pi / p_meas, rel=0.02)


# --- §9.4: light deflection -----------------------------------------------
def test_light_deflection_sun():
    from hartle.algorithms.ch09_light import deflection_arcsec
    # a ray grazing the Sun bends by ~1.75" (Eddington 1919; twice the Newtonian value)
    assert deflection_arcsec(696000.0, 1.476625) == pytest.approx(1.75, abs=0.02)


@pytest.mark.slow
def test_light_deflection_weak_field():
    from hartle.algorithms.ch09_light import measure_deflection, deflection_angle
    # an integrated weak-field ray matches the leading-order law 4 M / b
    assert measure_deflection(1000.0, 1.0) == pytest.approx(deflection_angle(1000.0, 1.0), rel=0.01)


# --- §9.3 / Ex 9.1: radial plunge & escape velocity -----------------------
def test_escape_velocity():
    from hartle.algorithms.ch09_plunge import escape_velocity
    assert escape_velocity(10.0, 1.0) == pytest.approx(np.sqrt(0.2))
    assert escape_velocity(2.0, 1.0) == pytest.approx(1.0)     # horizon: escape at light speed


def test_plunge_proper_vs_coordinate_time():
    from hartle.algorithms.ch09_plunge import proper_time_to_center, coordinate_time
    # proper time to the centre is finite, even across r = 2M
    assert np.isfinite(proper_time_to_center(2.0, 1.0)) and proper_time_to_center(2.0, 1.0) > 0
    # coordinate time grows without bound as r -> 2M
    assert coordinate_time(2.000001, 1.0) > coordinate_time(2.001, 1.0) > coordinate_time(2.1, 1.0) > 0


# --- §10: PPN parameters and solar-system tests ---------------------------
def test_ppn_reduces_to_gr():
    from hartle.algorithms.ch10_ppn import ppn_light_deflection, ppn_perihelion_precession
    from hartle.algorithms.ch09_light import deflection_angle
    from hartle.algorithms.ch09_precession import precession_per_orbit
    # gamma=beta=1 recovers the Sec 9 results; gamma=0 halves the deflection
    assert ppn_light_deflection(1e5, 1.0, 1.0) == pytest.approx(deflection_angle(1e5, 1.0))
    assert ppn_light_deflection(1e5, 1.0, 0.0) == pytest.approx(0.5 * deflection_angle(1e5, 1.0))
    assert ppn_perihelion_precession(5.79e7, 0.2056, 1.4766, 1.0, 1.0) == pytest.approx(
        precession_per_orbit(5.79e7, 0.2056, 1.4766))


def test_ppn_parameters_consistent_with_gr():
    from hartle.algorithms.ch10_ppn import GAMMA_CASSINI, BETA_MEASURED
    assert abs(GAMMA_CASSINI[0] - 1) < 1e-3 and abs(BETA_MEASURED[0] - 1) < 1e-3


# --- §11.1: gravitational lensing -----------------------------------------
def test_lensing_einstein_ring():
    from hartle.algorithms.ch11_lensing import image_positions
    tp, tm = image_positions(0.0, 2.0)        # perfect alignment -> images at +/- theta_E
    assert tp == pytest.approx(2.0) and tm == pytest.approx(-2.0)


def test_lensing_lens_equation_and_magnification():
    from hartle.algorithms.ch11_lensing import image_positions, magnification
    thE, beta = 1.5, 0.6
    tp, tm = image_positions(beta, thE)
    for th in (tp, tm):                        # each image satisfies beta = theta - theta_E^2/theta
        assert beta == pytest.approx(th - thE**2 / th)
    assert magnification(beta, thE) > 1.0


# --- §11.2: accretion-disk efficiency -------------------------------------
def test_accretion_efficiency():
    from hartle.algorithms.ch11_accretion import circular_orbit_energy, accretion_efficiency
    assert circular_orbit_energy(6.0, 1.0) == pytest.approx(np.sqrt(8 / 9))   # ISCO energy
    assert accretion_efficiency(1.0) == pytest.approx(1 - np.sqrt(8 / 9))     # ~5.7%
    assert circular_orbit_energy(1e6, 1.0) == pytest.approx(1.0, abs=1e-4)    # unbound far out


# --- §12.3: Kruskal-Szekeres coordinates ----------------------------------
def test_kruskal_identity():
    from hartle.algorithms.ch12_kruskal import kruskal_TX
    for t, r in [(3.0, 6.0), (1.5, 2.4), (2.0, 1.0)]:        # region I and region II
        T, X = kruskal_TX(t, r, 1.0)
        assert (X**2 - T**2) == pytest.approx((r / 2 - 1) * np.exp(r / 2))
    T, X = kruskal_TX(0.7, 0.0, 1.0)                          # r=0 -> singularity hyperbola
    assert (T**2 - X**2) == pytest.approx(1.0)


def test_kruskal_regular_at_horizon():
    from hartle.algorithms.ch12_kruskal import ef_metric_det, kruskal_conformal_factor
    assert ef_metric_det(2.0, 1.0) == pytest.approx(-1.0)    # EF metric regular at 2M
    assert kruskal_conformal_factor(2.0, 1.0) > 0            # Kruskal factor finite & positive


# --- §12.2: Oppenheimer-Snyder collapse -----------------------------------
def test_collapse_time():
    from hartle.algorithms.ch12_collapse import collapse_time_to_singularity, surface_trajectory
    tau, r = surface_trajectory(10.0, 1.0)
    assert collapse_time_to_singularity(10.0, 1.0) == pytest.approx(tau[-1])   # cycloid endpoint
    assert r[0] == pytest.approx(10.0) and r[-1] == pytest.approx(0.0, abs=1e-9)


def test_collapse_redshift_diverges():
    from hartle.algorithms.ch12_collapse import redshift_factor
    assert redshift_factor(2.0001, 1.0) > redshift_factor(3.0, 1.0) > 1
    assert redshift_factor(2.000001, 1.0) > 100               # frozen star fades to black


# --- §13: astrophysical black holes ---------------------------------------
def test_sgr_a_star_mass():
    from hartle.algorithms.ch13_astro import mass_from_kepler, M_SUN, AU, YEAR
    M = mass_from_kepler(1020 * AU, 16.05 * YEAR) / M_SUN     # S2 orbit -> Sgr A*
    assert 2e6 < M < 6e6                                       # ~4 million solar masses


def test_hawking_temperature_and_lifetime():
    from hartle.algorithms.ch13_astro import hawking_temperature, evaporation_time, M_SUN, YEAR
    assert hawking_temperature(M_SUN) == pytest.approx(6.2e-8, abs=1e-8)
    assert hawking_temperature(2 * M_SUN) == pytest.approx(hawking_temperature(M_SUN) / 2)  # T ~ 1/M
    assert 1e66 < evaporation_time(M_SUN) / YEAR < 1e68


# --- §14: geodetic precession & frame dragging ----------------------------
def test_geodetic_gravity_probe_b():
    from hartle.algorithms.ch14_geodetic import geodetic_rate, arcsec_per_year, R_ORBIT_GPB, M_EARTH
    geo = arcsec_per_year(geodetic_rate(R_ORBIT_GPB, M_EARTH))
    assert 6.4 < geo < 6.8                                   # ~6.6 arcsec/yr (GP-B)


def test_frame_dragging_scaling():
    from hartle.algorithms.ch14_geodetic import (frame_dragging_omega, geodetic_rate,
                                                 R_ORBIT_GPB, M_EARTH, J_EARTH)
    w = frame_dragging_omega(R_ORBIT_GPB, J_EARTH)
    assert frame_dragging_omega(R_ORBIT_GPB, 2 * J_EARTH) == pytest.approx(2 * w)        # prop. to J
    assert frame_dragging_omega(2 * R_ORBIT_GPB, J_EARTH) == pytest.approx(w / 8)        # prop. to 1/r^3
    assert geodetic_rate(R_ORBIT_GPB, M_EARTH) > 10 * w                                  # geodetic dominates


# --- §15: the Kerr rotating black hole ------------------------------------
def test_kerr_horizons():
    from hartle.algorithms.ch15_kerr import kerr_horizons
    assert kerr_horizons(0.0, 1.0) == (2.0, 0.0)             # Schwarzschild limit
    rp, rm = kerr_horizons(1.0, 1.0)
    assert rp == pytest.approx(1.0) and rm == pytest.approx(1.0)   # extremal merger
    assert kerr_horizons(1.1, 1.0) is None                  # naked singularity forbidden


def test_kerr_ergosphere_and_isco():
    from hartle.algorithms.ch15_kerr import ergosphere_radius, isco_radius, kerr_horizons
    assert ergosphere_radius(np.pi / 2, 0.9) == pytest.approx(2.0)            # equator -> 2M
    assert ergosphere_radius(0.0, 0.9) == pytest.approx(kerr_horizons(0.9)[0])  # pole -> r_+
    assert isco_radius(0.0) == pytest.approx(6.0)                            # a=0 -> 6M
    assert isco_radius(1.0, prograde=True) == pytest.approx(1.0)             # extremal prograde -> M
    assert isco_radius(1.0, prograde=False) == pytest.approx(9.0)            # extremal retrograde -> 9M


# --- §4: special relativity -----------------------------------------------
def test_lorentz_interval_invariant():
    from hartle.algorithms.ch04_sr import lorentz_boost, interval, velocity_addition
    tp, xp = lorentz_boost(2.0, 0.5, 0.6)
    assert interval(tp, xp) == pytest.approx(interval(2.0, 0.5))   # boost preserves s^2
    assert velocity_addition(0.9, 0.9) < 1.0                       # can't reach c
    assert velocity_addition(1.0, 0.5) == pytest.approx(1.0)       # light stays at c


def test_twin_paradox():
    from hartle.algorithms.ch04_sr import twin_proper_times, gamma
    home, trav = twin_proper_times(0.8, 10.0)
    assert trav == pytest.approx(2 * 10.0 / gamma(0.8)) and trav < home


def test_length_contraction_and_causal_structure():
    from hartle.algorithms.ch04_sr import length_contraction, gamma, classify_interval
    assert length_contraction(1.0, 0.8) == pytest.approx(1.0 / gamma(0.8))   # ruler -> 0.6
    assert classify_interval(2.0, 0.5) == "timelike"     # inside the light cone
    assert classify_interval(1.0, 1.0) == "null"         # on it
    assert classify_interval(0.5, 2.0) == "spacelike"    # outside (no causal contact)


# --- §5: special relativistic mechanics -----------------------------------
def test_four_momentum_mass_shell():
    from hartle.algorithms.ch05_mechanics import four_momentum, four_velocity, invariant_mass, ETA
    P = four_momentum(1.0, 0.8)
    assert P[0]**2 - P[1]**2 == pytest.approx(1.0)        # E^2 - p^2 = m^2 (mass shell)
    assert invariant_mass(P) == pytest.approx(1.0)        # single-particle inv. mass = rest mass
    u = four_velocity(0.8)
    assert (u @ ETA @ u) == pytest.approx(-1.0)           # four-velocity is unit timelike


def test_inelastic_collision_makes_mass():
    from hartle.algorithms.ch05_mechanics import inelastic_collision
    from hartle.algorithms.ch04_sr import gamma
    M, V = inelastic_collision(1.0, 0.8, 1.0, -0.8)       # symmetric head-on -> at rest
    assert V == pytest.approx(0.0)
    assert M == pytest.approx(2 * gamma(0.8))             # = 3.333..., the kinetic energy
    assert M > 2.0                                        # ...became rest mass (E = mc^2)


def test_antiproton_threshold():
    from hartle.algorithms.ch05_mechanics import threshold_kinetic_energy, M_PROTON_MEV
    K = threshold_kinetic_energy(M_PROTON_MEV, 4 * M_PROTON_MEV)   # p p -> p p p pbar
    assert K == pytest.approx(6 * M_PROTON_MEV)           # six proton rest energies
    assert K / 1000 == pytest.approx(5.63, abs=0.02)      # ~5.63 GeV (the Bevatron scale)


def test_photon_is_null():
    from hartle.algorithms.ch05_mechanics import photon_momentum, invariant_mass
    g = photon_momentum(2.0, (1.0, 0.0, 0.0))
    assert invariant_mass(g) == pytest.approx(0.0)        # massless: p.p = 0
    assert g[0] == pytest.approx(abs(g[1]))               # E = |p| (rides the light cone)


# --- §6: equivalence principle, gravitational redshift, GPS ---------------
def test_pound_rebka_redshift():
    from hartle.algorithms.ch06_gps import redshift_uniform
    assert redshift_uniform(22.5) == pytest.approx(2.45e-15, rel=0.02)   # Harvard tower


def test_clock_rate_deeper_runs_slower():
    from hartle.algorithms.ch06_gps import clock_rate, R_EARTH, R_GPS
    assert clock_rate(R_EARTH) < clock_rate(R_GPS) < 1.0   # deeper in the well = slower


def test_gps_clock_budget():
    from hartle.algorithms.ch06_gps import gps_shifts_per_day
    grav, vel, net = gps_shifts_per_day()
    assert grav == pytest.approx(45.7, abs=0.5)            # GR: satellite clock gains
    assert vel == pytest.approx(-7.2, abs=0.3)             # SR: orbital speed slows it
    assert net == pytest.approx(38.5, abs=0.5)             # the famous net offset


def test_gps_drift_and_crossover():
    from hartle.algorithms.ch06_gps import gps_position_error_per_day, crossover_radius, R_EARTH
    assert gps_position_error_per_day() / 1000 == pytest.approx(11.5, abs=1.0)  # km/day
    assert crossover_radius() == pytest.approx(1.5 * R_EARTH)                    # effects cancel


# --- §7: spatial geometry, proper distance, the Flamm paraboloid ----------
def test_proper_distance_exceeds_coordinate():
    from hartle.algorithms.ch07_embedding import proper_radial_distance, proper_radial_distance_exact
    L = proper_radial_distance(3.0, 10.0, 1.0)
    assert L == pytest.approx(8.78, abs=0.02)              # vs coordinate 7M
    assert L > 7.0                                         # space is radially stretched
    assert L == pytest.approx(proper_radial_distance_exact(3.0, 10.0, 1.0), rel=1e-6)  # numeric==closed form


def test_flamm_paraboloid():
    from hartle.algorithms.ch07_embedding import embedding_z, embedding_slope, g_rr
    assert embedding_z(2.0, 1.0) == pytest.approx(0.0)    # throat at r = 2M
    assert embedding_z(10.0, 1.0) == pytest.approx(8.0)   # sqrt(8 * 1 * 8) = 8
    assert 1.0 + embedding_slope(5.0, 1.0)**2 == pytest.approx(g_rr(5.0, 1.0))  # 1+(dz/dr)^2 = g_rr


def test_areal_radius():
    from hartle.algorithms.ch07_embedding import sphere_area, circumference
    assert sphere_area(10.0) == pytest.approx(4 * np.pi * 100.0)   # area defines r
    assert circumference(10.0) == pytest.approx(2 * np.pi * 10.0)


# --- §16: gravitational waves ---------------------------------------------
def test_chirp_mass_and_gw_frequency():
    from hartle.algorithms.ch16_gw import chirp_mass, gw_frequency
    assert chirp_mass(30.0, 30.0) == pytest.approx(30.0 / 2**0.2)   # equal masses
    assert gw_frequency(75.0) == pytest.approx(150.0)               # f_gw = 2 f_orb


def test_strain_and_displacement_ligo():
    from hartle.algorithms.ch16_gw import strain_amplitude, detector_displacement, M_SUN, MPC
    h = strain_amplitude(30 * M_SUN, 30 * M_SUN, 150.0, 400 * MPC)
    assert h == pytest.approx(1.9e-21, rel=0.15)        # GW150914 scale
    dL = detector_displacement(h, 4000.0)
    assert dL < 1e-15                                   # smaller than a proton (~1e-15 m)


def test_ring_area_preserved():
    from hartle.algorithms.ch16_gw import displace_ring
    X, Y = displace_ring(0.0, A_plus=0.1, A_cross=0.0)
    area = 0.5 * abs(np.sum(X * np.roll(Y, -1) - np.roll(X, -1) * Y))   # shoelace
    assert area == pytest.approx(np.pi, rel=0.02)       # traceless strain preserves area


def test_plus_polarization_stretches_x():
    from hartle.algorithms.ch16_gw import displace_ring
    X, Y = displace_ring(0.0, A_plus=0.2, A_cross=0.0)
    assert X.max() > 1.0 and Y.max() < 1.0              # '+' stretches x, squeezes y


# --- §20-22: the Einstein equation ----------------------------------------
def test_perfect_fluid_stress_energy():
    from hartle.algorithms.ch20_einstein import perfect_fluid_T, trace_T, eos_w
    T = perfect_fluid_T(1.0, 0.3)
    assert np.allclose(np.diag(T), [-1.0, 0.3, 0.3, 0.3])   # diag(-rho, p, p, p)
    assert trace_T(1.0, 0.3) == pytest.approx(-1.0 + 0.9)   # T = -rho + 3p
    assert eos_w(3.0, 1.0) == pytest.approx(1.0 / 3.0)      # radiation


def test_pressure_gravitates():
    from hartle.algorithms.ch20_einstein import active_gravitational_density
    assert active_gravitational_density(1.0, 0.0) > 0       # dust attracts
    assert active_gravitational_density(1.0, -1.0) < 0      # vacuum (Lambda) repels
    assert active_gravitational_density(1.0, -1.0 / 3.0) == pytest.approx(0.0)  # crossover w=-1/3


def test_newtonian_limit_uniform_sphere():
    from hartle.algorithms.ch20_einstein import newtonian_potential, enclosed_mass
    r = np.linspace(1e-3, 3.0, 4000)
    rho = np.where(r < 1.0, 3.0 / (4.0 * np.pi), 0.0)       # uniform sphere, M = 1, R = 1
    assert enclosed_mass(r, rho)[-1] == pytest.approx(1.0, rel=1e-2)
    Phi = newtonian_potential(r, rho)
    assert Phi[int(np.argmin(abs(r - 2.0)))] == pytest.approx(-0.5, rel=2e-2)   # exterior -M/r
    assert Phi[int(np.argmin(abs(r - 1.0)))] == pytest.approx(-1.0, rel=3e-2)   # surface -M/R


# --- §17-19: cosmology ----------------------------------------------------
def test_density_scaling():
    from hartle.algorithms.ch18_cosmology import density_scaling, redshift
    assert density_scaling(0.5, 0.0) == pytest.approx(8.0)        # matter  ~ a^-3
    assert density_scaling(0.5, 1.0 / 3.0) == pytest.approx(16.0)  # radiation ~ a^-4
    assert density_scaling(0.5, -1.0) == pytest.approx(1.0)       # vacuum: constant
    assert redshift(0.5) == pytest.approx(1.0)                    # 1+z = 1/a


def test_hubble_and_deceleration():
    from hartle.algorithms.ch18_cosmology import hubble_factor, deceleration_q0
    assert hubble_factor(1.0) == pytest.approx(1.0)              # E(today) = 1
    assert deceleration_q0() < 0                                 # our universe accelerates
    assert deceleration_q0(Om=1.0, Or=0.0, OL=0.0) == pytest.approx(0.5)   # matter-only decelerates


def test_critical_density_and_age():
    from hartle.algorithms.ch18_cosmology import critical_density, age_of_universe, hubble_time_Gyr
    assert critical_density(67.7) == pytest.approx(8.6e-27, rel=0.05)   # ~ few H atoms/m^3
    # Einstein-de Sitter (matter only): age = 2/3 of the Hubble time
    assert age_of_universe(Om=1.0, Or=0.0, OL=0.0) / hubble_time_Gyr() == pytest.approx(2.0 / 3.0, rel=1e-3)
    assert age_of_universe() == pytest.approx(13.7, abs=0.3)            # our universe, Gyr


def test_scale_factor_today():
    from hartle.algorithms.ch18_cosmology import scale_factor_evolution
    tau, a = scale_factor_evolution()
    assert a[int(np.argmin(abs(tau)))] == pytest.approx(1.0, abs=1e-3)  # a = 1 today (tau=0)
    assert a[0] < 0.01                                                 # Big Bang in the past


# --- §24: relativistic stars and the TOV equation -------------------------
def test_tov_rhs_formula():
    from hartle.algorithms.ch24_tov import tov_rhs, polytrope_rho_of_p
    eos = polytrope_rho_of_p(200.0, 2.0)
    r, m, p = 5.0, 0.3, 1e-3
    rho = eos(p)
    dm, dp = tov_rhs(r, [m, p], eos)
    assert dm == pytest.approx(4 * np.pi * r**2 * rho)
    assert dp == pytest.approx(-(rho + p) * (m + 4 * np.pi * r**3 * p) / (r * (r - 2 * m)))


def test_tov_maximum_mass_exists():
    from hartle.algorithms.ch24_tov import max_mass, M_SUN_KM
    Mmax, Rmax = max_mass(K=200.0)                       # GR signature: a turnover/maximum
    assert 1.5 < Mmax < 2.5                              # ~ neutron-star scale (M_sun)
    assert 9.0 < Rmax < 13.0                             # ~ 10-12 km
    assert 2 * Mmax * M_SUN_KM / Rmax < 8.0 / 9.0        # below the Buchdahl bound


def test_buchdahl_compactness_bound():
    from hartle.algorithms.ch24_tov import central_pressure_uniform, BUCHDAHL_COMPACTNESS
    assert BUCHDAHL_COMPACTNESS == pytest.approx(8.0 / 9.0)
    pc_loose = central_pressure_uniform(0.20, 1.0, 1.0)   # 2M/R = 0.4: finite
    pc_tight = central_pressure_uniform(0.444, 1.0, 1.0)  # 2M/R ~ 0.888: near divergence
    assert pc_loose > 0
    assert pc_tight > 100 * pc_loose                      # blows up approaching 8/9


# --- §23: GW emission and the Hulse-Taylor binary -------------------------
def test_eccentricity_enhancement():
    from hartle.algorithms.ch23_gwemission import eccentricity_enhancement
    assert eccentricity_enhancement(0.0) == pytest.approx(1.0)        # circular: no boost
    assert eccentricity_enhancement(0.6171) == pytest.approx(11.85, rel=0.02)  # Hulse-Taylor


def test_hulse_taylor_period_decay():
    from hartle.algorithms.ch23_gwemission import (period_decay_rate, chirp_mass,
                                                   HT_M1, HT_M2, HT_PB, HT_E, HT_PDOT_OBSERVED)
    Pdot = period_decay_rate(HT_M1, HT_M2, HT_PB, HT_E)
    assert Pdot == pytest.approx(-2.40e-12, rel=0.02)                 # GR prediction
    assert Pdot == pytest.approx(HT_PDOT_OBSERVED, rel=0.01)          # matches observation ~0.2%
    assert chirp_mass(HT_M1, HT_M2) == pytest.approx(1.23, abs=0.02)


def test_orbital_geometry_and_shift():
    from hartle.algorithms.ch23_gwemission import (semi_major_axis, cumulative_periastron_shift,
                                                   period_decay_rate, HT_M1, HT_M2, HT_PB, HT_E, YEAR)
    assert semi_major_axis(HT_M1, HT_M2, HT_PB) == pytest.approx(1.95e9, rel=0.02)   # m
    Pdot = period_decay_rate(HT_M1, HT_M2, HT_PB, HT_E)
    shift = cumulative_periastron_shift(30 * YEAR, Pdot, HT_PB)
    assert shift == pytest.approx(-38.6, abs=2.0)                      # s, the famous parabola
