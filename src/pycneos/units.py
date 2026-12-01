"""Constants and conversions. Values match LALSuite."""

C_SI = 299792458.0
G_SI = 6.67430e-11
MSUN_SI = 1.988409870698051e30
MRSUN_SI = G_SI * MSUN_SI / C_SI**2      # 1476.6 m

GEOM_PER_SI = G_SI / C_SI**4             # Pa or J/m^3  ->  m^-2
CGS_PER_SI = 10.0                        # Pa -> dyn/cm^2, J/m^3 -> erg/cm^3

# Notation used throughout pycneos:
#   eps  energy density (rest mass included); in cgs quoted as eps/c^2 [g/cm^3]
#   p    pressure [dyn/cm^2]
#   rho  rest-mass density [g/cm^3]