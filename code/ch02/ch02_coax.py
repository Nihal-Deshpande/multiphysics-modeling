"""Section 2.3 -- Coordinates change the answer: a coaxial cable solved in r."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check

# BEGIN given
a, b = 0.42e-3, 1.475e-3     # inner-conductor and shield radii, m
C_0 = 299792458.0            # speed of light in vacuum (exact), m/s
eps_r = 2.25                 # relative permittivity of polyethylene
EPS_0 = 8.8541878188e-12     # vacuum permittivity (CODATA 2022), F/m
V = 1.0                      # inner conductor at V, shield at 0 V
# END given


# BEGIN solve
def coax_grid(N):
    """Capacitance per length from (1/r) d/dr (r dphi/dr) = 0 on N intervals in r."""
    r = np.linspace(a, b, N + 1); dr = r[1] - r[0]
    r_half = 0.5 * (r[:-1] + r[1:])              # radii midway between nodes
    A = np.zeros((N + 1, N + 1)); rhs = np.zeros(N + 1)
    A[0, 0] = 1.0; rhs[0] = V                    # Dirichlet: inner conductor
    A[N, N] = 1.0                                # Dirichlet: shield at 0 V
    for i in range(1, N):                        # flux in = flux out, per radian
        A[i, i - 1:i + 2] = [r_half[i - 1], -(r_half[i - 1] + r_half[i]), r_half[i]]
    phi = np.linalg.solve(A, rhs)
    flux = r_half[0] * (phi[0] - phi[1]) / dr    # r * (-dphi/dr), the same in every interval
    return 2 * np.pi * eps_r * EPS_0 * flux / V


C_exact = 2 * np.pi * eps_r * EPS_0 / np.log(b / a)          # cylindrical solution
Z_0 = np.log(b / a) / (2 * np.pi * C_0 * EPS_0 * np.sqrt(eps_r))   # (1/2pi) sqrt(mu_0/eps) ln(b/a), ohm
C_from_Z = np.sqrt(eps_r) / (C_0 * Z_0)                     # C' = sqrt(eps_r)/(c_0 Z_0)
v_wave = C_0 / np.sqrt(eps_r)                                # wave speed in the cable, m/s
C_plate = eps_r * EPS_0 * 2 * np.pi * (a + b) / 2 / (b - a)  # flat-plate guess
Cs = np.array([coax_grid(N) for N in (10, 20, 40)])
errs = np.abs(Cs - C_exact) / C_exact
p_obs = np.log2(errs[-2] / errs[-1])
# END solve

put("ch02.coax.a", a, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch02.coax.b", b, unit=r"\milli\metre", scale=1e-3, digits=4)
put("ch02.coax.epsr", eps_r, digits=3)
put("ch02.coax.Cexact", C_exact, unit=r"\pico\farad\per\metre", scale=1e-12, digits=4)
put("ch02.coax.Zzero", Z_0, unit=r"\ohm", digits=3)
put("ch02.coax.vwave", v_wave, unit=r"\metre\per\second", digits=3)
put("ch02.coax.Cplate", C_plate, unit=r"\pico\farad\per\metre", scale=1e-12, digits=4)
put("ch02.coax.plateerr", C_plate / C_exact - 1, unit=r"\percent", scale=1e-2, digits=2)
put("ch02.coax.errten", errs[0], digits=2, rtol=1e-6)
put("ch02.coax.errforty", errs[-1], digits=2, rtol=1e-6)
put("ch02.coax.p", p_obs, fixed=2, rtol=1e-6)
check(abs(p_obs - 2) < 0.05 and errs[-1] < 1e-3, "ch02_coax.py: abs(p_obs - 2) < 0.05 and errs[-1] < 1e-3")
check(abs(C_from_Z / C_exact - 1) < 1e-12, "ch02_coax.py: the two forms of C' agree")
check(C_plate / C_exact - 1 > 0.05, "ch02_coax.py: the wrong coordinates are visibly wrong")
