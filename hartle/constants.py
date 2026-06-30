"""Physical constants and unit conversions for Hartle, Appendix A.

Hartle works in **geometrized units** with ``G = c = 1``, so mass, length, and
time all share a single unit. A mass ``M`` (kg) becomes a length ``G M / c^2``
(metres) or a time ``G M / c^3`` (seconds). The helpers here convert between SI
and geometrized units; the solar mass is the natural yardstick (``M_sun`` is
about 1.477 km).
"""

# --- SI reference values (CODATA / IAU) ---
C_SI = 2.997_924_58e8        # speed of light (m/s)
G_SI = 6.674_30e-11          # gravitational constant (m^3 kg^-1 s^-2)

M_SUN_KG = 1.988_92e30       # solar mass (kg)
M_EARTH_KG = 5.972_2e24      # Earth mass (kg)

# --- Geometrized-unit conversion factors (G = c = 1) ---
KG_TO_M = G_SI / C_SI**2     # 1 kg  -> metres   (G/c^2)
KG_TO_S = G_SI / C_SI**3     # 1 kg  -> seconds  (G/c^3)

# Solar mass expressed as a length and a time.
M_SUN_M = M_SUN_KG * KG_TO_M     # ~1.477e3 m
M_SUN_KM = M_SUN_M / 1.0e3       # ~1.477 km
M_SUN_S = M_SUN_KG * KG_TO_S     # ~4.93e-6 s

# Astronomical distances (km).
AU_KM = 1.495_978_707e8
PARSEC_KM = 3.085_677_581e13
LIGHT_YEAR_KM = 9.460_730_472e12


def mass_to_length(m_kg):
    """Geometrized length (metres) of a mass given in kg: ``G m / c^2``."""
    return m_kg * KG_TO_M


def mass_to_time(m_kg):
    """Geometrized time (seconds) of a mass given in kg: ``G m / c^3``."""
    return m_kg * KG_TO_S


def solar_masses_to_km(m_sun):
    """Convert a mass in solar masses to its geometrized length in km."""
    return m_sun * M_SUN_KM
