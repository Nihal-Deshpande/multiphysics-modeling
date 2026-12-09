"""Section 3.6 -- What Bi < 0.1 means for a plate, a long cylinder and a sphere.

For each shape the first eigenvalue beta_1 of the exact (one-term) solution is
found by bisection at the lumped limit Bi = h L_c / k = 0.1 (L_c = V/A). Two
numbers follow: the internal temperature difference, surface against centre,
as a fraction of the centre excess, and how much faster the lumped model decays
than the exact first mode.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from scipy.special import j0, j1
from scipy.integrate import quad
from bookio import check, put

# BEGIN given
Bi = 0.1                     # lumped Biot number on L_c = V/A
# silicon wafer in rapid thermal processing, cooled by radiation from both faces
T_w, T_wall = 1273.15, 300.0          # wafer and chamber-wall temperatures, K
eps_w, s_w = 0.7, 775e-6              # emissivity above ~650 C (Timans 1993), wafer thickness, m
T_end = 973.15                        # end of the cool-down studied, K (700 C, still above 650 C)
rho_si = 2330.0                       # kg/m^3
T_si = np.array([1200.0, 1500.0])     # K; Incropera et al. Table A.1, silicon
k_si_tab, c_si_tab = np.array([25.7, 22.7]), np.array([967.0, 992.0])
sigma_SB = 5.670374419e-8             # Stefan-Boltzmann constant, W/(m^2 K^4)
# a steel cantilever under a changing load: E (EN 1993-1-1), rho (Incropera A.1)
E_st, rho_st, L_br = 210e9, 7854.0, 0.5    # Young's modulus, Pa; density, kg/m^3; length, m
b_br, t_br = 0.040, 0.010                  # width and thickness of the cross-section, m
# lumped limit L_c < 0.1 k / h for two cases (k from Incropera A.1, A.3)
k_ss, h_air = 14.9, 100.0             # stainless steel AISI 304 in forced air
k_gl, h_wat = 1.4, 500.0              # borosilicate glass in water
# END given


# BEGIN solve
def bisect(g, a, b):
    for _ in range(200):
        m = (a + b) / 2
        if np.sign(g(m)) == np.sign(g(a)):
            a = m
        else:
            b = m
    return (a + b) / 2


# conduction length ell (half-thickness or radius) and L_c = ell / n_shape
shapes = {
    # name: (n = ell / L_c, eigenvalue equation g(beta) = 0 with Bi_ell = n Bi,
    #        surface over centre in the first mode)
    "plate": (1, lambda b, B: b * np.tan(b) - B, lambda b: np.cos(b)),
    "cyl": (2, lambda b, B: b * j1(b) / j0(b) - B, lambda b: j0(b)),
    "sph": (3, lambda b, B: 1 - b / np.tan(b) - B, lambda b: np.sin(b) / b),
}
upper = {"plate": np.pi / 2, "cyl": 2.404825557695773, "sph": np.pi}
res = {}
for name, (n, g, ratio) in shapes.items():
    B = n * Bi
    beta = bisect(lambda b: g(b, B), 1e-9, upper[name] - 1e-9)
    diff = 1 - ratio(beta)                 # (theta_c - theta_s) / theta_c
    faster = n * B / beta**2 - 1           # lumped rate n Bi_ell over exact beta^2, minus 1
    res[name] = (B, beta, diff, faster)
k_si = np.interp(T_w, T_si, k_si_tab)
c_si = np.interp(T_w, T_si, c_si_tab)
h_tan = 4 * eps_w * sigma_SB * T_w**3                              # small-signal (tangent)
h_sec = eps_w * sigma_SB * (T_w**4 - T_wall**4) / (T_w - T_wall)  # secant, to the walls
Bi_w = h_tan * (s_w / 2) / k_si
tau_tan = rho_si * c_si * (s_w / 2) / h_tan
tau_sec = rho_si * c_si * (s_w / 2) / h_sec
t_diff = s_w**2 / (np.pi**2 * k_si / (rho_si * c_si))              # through-thickness diffusion
c_wave = np.sqrt(E_st / rho_st)
t_wave = L_br / c_wave
t_axial = 4 * L_br / c_wave                                        # fixed-free axial period
f_bend = 1.8751040687**2 / (2 * np.pi) * np.sqrt(E_st * t_br**2 / (12 * rho_st)) / L_br**2
# radiative cool-down with the lamps off, constant c_p, T^4 law (separable: t = int dT / rate)
C_area = rho_si * c_si * s_w / 2                                    # heat capacity per face area
rate = lambda T: eps_w * sigma_SB * (T**4 - T_wall**4) / C_area     # cooling rate, K/s
T_e = T_wall + (T_w - T_wall) / np.e
t_1e = quad(lambda T: 1 / rate(T), T_e, T_w, epsabs=0, epsrel=1e-12)[0]
t_end = quad(lambda T: 1 / rate(T), T_end, T_w, epsabs=0, epsrel=1e-12)[0]
t_end_sec = tau_sec * np.log((T_w - T_wall) / (T_end - T_wall))
rate0 = (T_w - T_wall) / tau_sec
L_fin = np.sqrt(k_si * s_w / (2 * h_tan))                           # lateral evening-out length
Lc_ss, Lc_gl = 0.1 * k_ss / h_air, 0.1 * k_gl / h_wat
# sphere at the limit (Bi_r = 0.3): largest error of the lumped mean, in units of theta_i
Br = 3 * Bi
betas = np.array([bisect(lambda b: 1 - b / np.tan(b) - Br, (n - 1) * np.pi + 1e-9,
                         n * np.pi - 1e-9) for n in range(1, 201)])
Cn = 4 * (np.sin(betas) - betas * np.cos(betas)) / (2 * betas - np.sin(2 * betas))
wn = 3 * (np.sin(betas) - betas * np.cos(betas)) / betas**3        # volume mean of each mode
Fo = np.linspace(0, 3, 30001)
mean_ex = (Cn * wn * np.exp(-np.outer(Fo, betas**2))).sum(axis=1)
mean_err = np.max(np.abs(np.exp(-3 * Br * Fo) - mean_ex))
# END solve

put("ch03.lump.Tw", T_w - 273.15, unit=r"\degreeCelsius", digits=4)
put("ch03.lump.epsw", eps_w, digits=1)
put("ch03.lump.sw", s_w, unit=r"\micro\metre", scale=1e-6, digits=3)
put("ch03.lump.htan", h_tan, unit=r"\watt\per\square\metre\per\kelvin", digits=3)
put("ch03.lump.hsec", h_sec, unit=r"\watt\per\square\metre\per\kelvin", digits=3)
put("ch03.lump.Biw", Bi_w, digits=2)
put("ch03.lump.tautan", tau_tan, unit=r"\second", digits=2)
put("ch03.lump.tausec", tau_sec, unit=r"\second", digits=2)
put("ch03.lump.tdiff", t_diff, unit=r"\milli\second", scale=1e-3, digits=2)
put("ch03.lump.cwave", c_wave, unit=r"\kilo\metre\per\second", scale=1e3, digits=2)
put("ch03.lump.Lbr", L_br, unit=r"\metre", digits=1)
put("ch03.lump.Twall", T_wall, unit=r"\kelvin", digits=3)
put("ch03.lump.rate0", rate0, unit=r"\kelvin\per\second", digits=3)
put("ch03.lump.tonee", t_1e, unit=r"\second", digits=2)
put("ch03.lump.Tend", T_end - 273.15, unit=r"\degreeCelsius", digits=3)
put("ch03.lump.tend", t_end, unit=r"\second", digits=2)
put("ch03.lump.tendsec", t_end_sec, unit=r"\second", digits=2)
put("ch03.lump.Lfin", L_fin, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch03.lump.Est", E_st, unit=r"\giga\pascal", scale=1e9, digits=3)
put("ch03.lump.rhost", rho_st, unit=r"\kilogram\per\cubic\metre", digits=4)
put("ch03.lump.bbr", b_br, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch03.lump.tbr", t_br, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch03.lump.taxial", t_axial, unit=r"\milli\second", scale=1e-3, digits=2)
put("ch03.lump.fbend", f_bend, unit=r"\hertz", digits=2)
put("ch03.lump.Tbend", 1 / f_bend, unit=r"\milli\second", scale=1e-3, digits=2)
put("ch03.lump.Lcss", Lc_ss, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch03.lump.Lcgl", Lc_gl, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch03.lump.meanerr", mean_err * 100, unit=r"\percent", digits=2, rtol=1e-6)
check(Bi_w < 0.01 and tau_sec > tau_tan and t_1e > tau_sec and t_end > t_end_sec,
      "ch03_lumped: Bi_w < 0.01 and tau_sec > tau_tan and t_1e > tau_sec and t_end > t_end_sec")

for name, (B, beta, diff, faster) in res.items():
    put(f"ch03.lump.Bi{name}", B, digits=2)
    put(f"ch03.lump.beta{name}", beta, digits=4, rtol=1e-8)
    put(f"ch03.lump.diff{name}", diff * 100, unit=r"\percent", digits=2, rtol=1e-8)
    put(f"ch03.lump.fast{name}", faster * 100, unit=r"\percent", digits=2, rtol=1e-8)
check(res["plate"][2] < res["cyl"][2] < res["sph"][2],
      "ch03_lumped: res[\"plate\"][2] < res[\"cyl\"][2] < res[\"sph\"][2]")
