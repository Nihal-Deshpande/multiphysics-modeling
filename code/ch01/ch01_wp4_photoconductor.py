"""Worked Problem 1.4 -- Excess carriers in a silicon photoconductor (semiconductor)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check
from first_order import first_order_response, time_to_reach

# BEGIN given
N_A = 1.0e21      # acceptor density (p-type), 1/m^3 (= 1e15 cm^-3)
g = 1.0e25        # optical generation rate, 1/(m^3 s)
tau_n = 1.0e-6    # excess-carrier (minority-electron) lifetime, s
mu_n = 0.14       # electron mobility, m^2/(V s) (Appendix B, undoped limit)
mu_p = 0.045      # hole mobility, m^2/(V s) (Appendix B, undoped limit)
ell = 5.0e-3      # bar length between the contacts, m
w = 1.0e-3        # bar width, m
H = 0.10e-3       # bar thickness, m
V_b = 2.5         # bias voltage, V
T = 300.0         # bar temperature, K
lam_0 = 1064e-9   # vacuum wavelength of the light, m
lam_tab = np.array([1060e-9, 1070e-9])   # tabulated wavelengths around lam_0, m (Green 2008)
alpha_tab = np.array([11.1e2, 8.0e2])     # absorption coefficient of Si at 300 K, 1/m (Green 2008)
n_tab = np.array([3.551, 3.548])          # refractive index of Si at 300 K (Green 2008)
alpha = np.exp(np.interp(lam_0, lam_tab, np.log(alpha_tab)))   # linear in ln(alpha), 1/m
n_r = np.interp(lam_0, lam_tab, n_tab)         # linear interpolation to lam_0
E_g = 1.12        # band gap of Si at 300 K, eV (Appendix B)
e = 1.602176634e-19   # elementary charge, C (exact in SI)
k_B = 1.380649e-23    # Boltzmann constant, J/K (exact in SI)
h_P = 6.62607015e-34  # Planck constant, J s (exact in SI)
c_0 = 299792458.0     # speed of light in vacuum, m/s (exact in SI)
# END given

# BEGIN solve
dn_ss = g * tau_n                              # steady excess density, 1/m^3
dn_tau = first_order_response(tau_n, 0.0, dn_ss, tau_n)
t_on99 = time_to_reach(0.99 * dn_ss, 0.0, dn_ss, tau_n)
t_off10 = time_to_reach(0.10 * dn_ss, dn_ss, 0.0, tau_n)
d_sigma = e * (mu_n + mu_p) * dn_ss            # extra conductivity, S/m
d_G = d_sigma * w * H / ell                    # extra conductance, S
I_ph = d_G * V_b                               # photocurrent, A

# dark state: holes from the acceptors carry the current
sigma_0 = e * mu_p * N_A                       # dark conductivity, S/m
G_0 = sigma_0 * w * H / ell                    # dark conductance, S
I_0 = G_0 * V_b                                # dark current, A

# validity of the uniform model (assumptions A1, A2)
inj = dn_ss / N_A                              # injection level, low if << 1
V_T = k_B * T / e                              # thermal voltage, V
D_n = mu_n * V_T                               # electron diffusion coefficient (Einstein), m^2/s
L_n = np.sqrt(D_n * tau_n)                     # diffusion length, m
E_field = V_b / ell                            # field along the bar, V/m
L_E = mu_n * E_field * tau_n                   # drift length, m
# steady drift-diffusion of the minority electrons with ohmic ends (dn = 0):
# D_n dn'' - mu_n E dn' - dn/tau_n + g = 0 on 0 < x < ell; dn/(g tau_n) = 1 + a1 e^{m1 (x-ell)} + a2 e^{m2 x}
v_d = mu_n * E_field                           # drift velocity, m/s
root = np.sqrt(v_d**2 + 4.0 * D_n / tau_n)
m1 = (v_d + root) / (2.0 * D_n)                # positive root, 1/m
m2 = (v_d - root) / (2.0 * D_n)                # negative root, 1/m
q1, q2 = np.exp(-m1 * ell), np.exp(m2 * ell)   # both tiny: stable form
M = np.array([[q1, 1.0], [1.0, q2]])
a1, a2 = np.linalg.solve(M, [-1.0, -1.0])
mean_ratio = 1.0 + a1 * (1.0 - q1) / (m1 * ell) + a2 * (q2 - 1.0) / (m2 * ell)
# surfaces (all four faces): 1/tau_eff = 1/tau_n + 2 S/H + 2 S/w; tau_eff >= 0.95 tau_n needs S <= S_max
S_max = (1.0 / 0.95 - 1.0) / (tau_n * (2.0 / H + 2.0 / w))  # surface recombination velocity, m/s

# light that produces g (the optical-semiconductor bridge)
lam_g = h_P * c_0 / (E_g * e)                  # absorption edge of Si, m
R_F = ((n_r - 1.0) / (n_r + 1.0))**2           # reflectance of the bare top face
absorbed = 1.0 - np.exp(-alpha * H)            # fraction of the entering light absorbed in H
photon = h_P * c_0 / lam_0                     # photon energy, J
P_opt = g * H * ell * w * photon / ((1.0 - R_F) * absorbed)   # optical power on the top face, W

# carrier count check after switch-off: all stored carriers recombine
N_pts = 30001
n_end = 30                                     # run length, lifetimes
Vol = ell * w * H                              # bar volume, m^3
t = np.linspace(0.0, n_end * tau_n, N_pts)
dn = first_order_response(t, dn_ss, 0.0, tau_n)
N_recomb = np.trapezoid(dn / tau_n, t) * Vol   # recombined carriers
N_stored = dn_ss * Vol
balance = (N_recomb - N_stored) / N_stored

# self-heating (A5): Joule heating by the dark current and absorbed light, both end as heat
P_dark = I_0 * V_b                             # W
P_abs = P_opt * (1.0 - R_F) * absorbed         # absorbed optical power, W
R_sink = 10.0                                  # assumed thermal resistance bar-to-heat-sink, K/W
dT_self = (P_dark + P_abs) * R_sink            # temperature rise, K
tc_I0 = -2.2 / T                               # (1/I_0) dI_0/dT for mu_p ~ T^-2.2 (lattice scattering), 1/K
drift_frac = abs(tc_I0) * I_0 * 1.0 / I_ph     # change of I_0 for a 1 K drift, as a fraction of I_ph
# ionised-impurity scattering at N_A (A4): Masetti et al. 1983 fit, mu(N)/mu_max
N_cm = N_A * 1e-6
mas = lambda mmin, mmax, Cr, a: (mmin + (mmax - mmin) / (1.0 + (N_cm / Cr)**a)) / mmax
red_p = 1.0 - mas(44.9, 470.5, 2.23e17, 0.719)  # holes (boron)
red_n = 1.0 - mas(68.5, 1414.0, 9.20e16, 0.711) # electrons (phosphorus parameters)
# passivating film on the top face (A3): oxide of thickness d_ox changes R_F
n_ox, d_ox = 1.45, 20e-9
r1, r2 = (1.0 - n_ox) / (1.0 + n_ox), (n_ox - n_r) / (n_ox + n_r)
ph = np.exp(-2j * 2 * np.pi * n_ox * d_ox / lam_0)
R_film = abs((r1 + r2 * ph) / (1.0 + r1 * r2 * ph))**2
dR_film = abs(R_film - R_F) / R_F
# END solve

put("ch01.pc.NA", N_A, unit=r"\per\cubic\metre", digits=2)
put("ch01.pc.NAcm", N_A * 1e-6, unit=r"\per\cubic\centi\metre", digits=2)
put("ch01.pc.g", g, unit=r"\per\cubic\metre\per\second", digits=2)
put("ch01.pc.tau", tau_n, unit=r"\micro\second", scale=1e-6, digits=2)
put("ch01.pc.mun", mu_n, unit=r"\square\metre\per\volt\per\second", digits=2)
put("ch01.pc.mup", mu_p, unit=r"\square\metre\per\volt\per\second", digits=2)
put("ch01.pc.ell", ell, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch01.pc.w", w, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch01.pc.H", H, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch01.pc.Vb", V_b, unit=r"\volt", digits=2)
put("ch01.pc.T", T, unit=r"\kelvin", digits=3)
put("ch01.pc.lam", lam_0, unit=r"\nano\metre", scale=1e-9, digits=4)
put("ch01.pc.alpha", alpha, unit=r"\per\metre", digits=2)
put("ch01.pc.nr", n_r, digits=3)
put("ch01.pc.dnss", dn_ss, unit=r"\per\cubic\metre", digits=3)
put("ch01.pc.dntau", dn_tau, unit=r"\per\cubic\metre", digits=3)
put("ch01.pc.dntaufrac", dn_tau / dn_ss, unit=r"\percent", scale=1e-2, digits=3)
put("ch01.pc.ton99", t_on99, unit=r"\micro\second", scale=1e-6, digits=3)
put("ch01.pc.toff10", t_off10, unit=r"\micro\second", scale=1e-6, digits=3)
put("ch01.pc.dsigma", d_sigma, unit=r"\siemens\per\metre", digits=3)
put("ch01.pc.dG", d_G, unit=r"\micro\siemens", scale=1e-6, digits=3)
put("ch01.pc.Iph", I_ph, unit=r"\micro\ampere", scale=1e-6, digits=3)
put("ch01.pc.sigmazero", sigma_0, unit=r"\siemens\per\metre", digits=3)
put("ch01.pc.Gzero", G_0, unit=r"\micro\siemens", scale=1e-6, digits=3)
put("ch01.pc.Izero", I_0, unit=r"\milli\ampere", scale=1e-3, digits=3)
put("ch01.pc.dGfrac", d_G / G_0, unit=r"\percent", scale=1e-2, digits=2)
put("ch01.pc.inj", inj, digits=2)
put("ch01.pc.Dn", D_n, unit=r"\square\metre\per\second", digits=3)
put("ch01.pc.Ln", L_n, unit=r"\micro\metre", scale=1e-6, digits=2)
put("ch01.pc.LE", L_E, unit=r"\micro\metre", scale=1e-6, digits=2)
put("ch01.pc.meanratio", mean_ratio, digits=3, rtol=1e-7)
put("ch01.pc.meanloss", 1.0 - mean_ratio, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-6)
put("ch01.pc.Smax", S_max, unit=r"\metre\per\second", digits=2)
put("ch01.pc.lamg", lam_g, unit=r"\micro\metre", scale=1e-6, digits=3)
put("ch01.pc.RF", R_F, digits=3)
put("ch01.pc.alphaH", alpha * H, digits=2)
put("ch01.pc.absorbed", absorbed, unit=r"\percent", scale=1e-2, digits=2)
put("ch01.pc.Popt", P_opt, unit=r"\milli\watt", scale=1e-3, digits=2)
put("ch01.pc.Npts", N_pts, digits=5)
put("ch01.pc.nend", n_end, digits=2)
put("ch01.pc.Nstored", N_stored, digits=3)
put("ch01.pc.balance", abs(balance), digits=2, atol=1e-12)
put("ch01.pc.Pdark", P_dark, unit=r"\milli\watt", scale=1e-3, digits=2)
put("ch01.pc.Pabs", P_abs, unit=r"\milli\watt", scale=1e-3, digits=2)
put("ch01.pc.Rsink", R_sink, unit=r"\kelvin\per\watt", digits=2)
put("ch01.pc.dTself", dT_self, unit=r"\kelvin", digits=1)
put("ch01.pc.tcIzero", tc_I0, unit=r"\percent\per\kelvin", scale=1e-2, digits=2)
put("ch01.pc.driftfrac", drift_frac, unit=r"\percent", scale=1e-2, digits=2)
put("ch01.pc.redp", red_p, unit=r"\percent", scale=1e-2, digits=1)
put("ch01.pc.redn", red_n, unit=r"\percent", scale=1e-2, digits=1)
put("ch01.pc.dox", d_ox, unit=r"\nano\metre", scale=1e-9, digits=2)
put("ch01.pc.dRfilm", dR_film, unit=r"\percent", scale=1e-2, digits=1)

# validation: the build stops if a check fails
check(abs(balance) < 1e-6, "balance check failed")
check(inj < 0.1, "not low-level injection")
check(L_E < 0.05 * ell and L_n < 0.05 * ell, "transport to the contacts not negligible")
check(lam_0 < lam_g, "photon energy below the band gap: no generation")
check(0.95 < mean_ratio < 1.0, "uniform model off by more than 5 %")
check(dT_self < 0.1 and dR_film < 0.02, "self-heating or film reflectance too large")
