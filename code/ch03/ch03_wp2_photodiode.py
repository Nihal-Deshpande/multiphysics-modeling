"""Worked Problem 3.2 -- A photodiode and its load resistor: signal size against speed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from scipy.integrate import solve_ivp
from bookio import check, put, figure_path

# BEGIN given
R_resp = 0.5           # responsivity, A/W
P = 100e-6             # optical power while the pulse is on, W
C = 10e-12             # junction plus input capacitance, F
R_L = (50.0, 10e3)     # the two load resistors, ohm
T_p = 100e-9           # optical pulse length (pulse width T_w in the text), s
lam = 850e-9           # wavelength of the light, m
V_b = 5.0              # reverse bias, V
W_dep = 30e-6          # depletion (intrinsic-layer) width of the PIN diode, m
# field-dependent drift velocity (Caughey-Thomas form, Canali et al. 1975 parameters)
mu_n, mu_p = 1400e-4, 450e-4   # low-field mobilities of Si (Appendix B), m^2/(V s)
v_sat = 1.0e5                  # saturation velocity of electrons in Si (Sze & Ng; Appendix B), m/s
vs_n, beta_n = 1.07e5, 1.11    # electrons: fitted saturation velocity (m/s), exponent
vs_p, beta_p = 8.37e4, 1.21    # holes
n_si = 3.650           # refractive index of Si at 850 nm (Green 2008)
eps_r = 11.9           # relative permittivity of Si (Sze & Ng)
eps_0 = 8.8541878188e-12   # vacuum permittivity (CODATA 2022), F/m
V_FD = 3.0             # full-depletion voltage of the intrinsic layer, V
C_buf, C_probe = 0.5e-12, 10e-12   # buffer input capacitance; a 10:1 scope probe, F
alpha_abs = 535e2      # absorption coefficient of Si at 850 nm (Green 2008), 1/m
e_ch = 1.602176634e-19     # elementary charge (exact SI value), C
h_P = 6.62607015e-34       # Planck constant (exact SI value), J s
c_0 = 299792458.0          # speed of light in vacuum (exact SI value), m/s
# END given

# BEGIN solve
I = R_resp * P                                   # photocurrent, A
res = {}
for R in R_L:
    tau = R * C
    f = lambda t, v, i: (i - v / R) / C          # C dv/dt = i - v/R
    o = dict(method="RK45", rtol=1e-10, atol=1e-14)
    s = solve_ivp(f, (0, T_p), [0.0], args=(I,), **o)
    peak = s.y[0, -1]
    exact = I * R * (1 - np.exp(-T_p / tau))
    res[R] = dict(tau=tau, vss=I * R, f3=1 / (2 * np.pi * tau), tr=tau * np.log(9),
                  peak=peak, err=abs(peak - exact) / exact)
gbw = I / (2 * np.pi * C)                        # V_ss x f_3dB, the same for every R
eta = R_resp * h_P * c_0 / (e_ch * lam)          # quantum efficiency behind R_resp
R_max = e_ch * lam / (h_P * c_0)                 # responsivity at eta = 1, A/W
f_abs = 1 - np.exp(-alpha_abs * W_dep)          # share absorbed within the intrinsic layer
E_f = V_b / W_dep                                # field in the i-layer (built-in voltage neglected), V/m
def v_drift(mu, vs, beta):
    return mu * E_f / (1 + (mu * E_f / vs)**beta)**(1 / beta)
v_e, v_h = v_drift(mu_n, vs_n, beta_n), v_drift(mu_p, vs_p, beta_p)
t_tre, t_trh = W_dep / v_e, W_dep / v_h            # transit times across the i-layer, s
R_bare = ((n_si - 1) / (n_si + 1))**2              # reflectance of a bare Si face
eta_bare = (1 - R_bare) * f_abs                    # largest eta without a coating
R_ar = 1 - eta / f_abs                             # largest reflectance that allows eta
area = C * W_dep / (eps_r * eps_0)                 # geometric capacitance -> area, m^2
v_min = V_b - I * R_L[1]                           # smallest reverse bias across the diode
check(v_min > V_FD and eta_bare < eta < f_abs and t_trh > t_tre,
      "ch03_wp2_photodiode: v_min > V_FD and eta_bare < eta < f_abs and t_trh > t_tre")
check(eta < 1,
      "ch03_wp2_photodiode: eta < 1")
# END solve

put("ch03.pd.resp", R_resp, unit=r"\ampere\per\watt", digits=2)
put("ch03.pd.P", P, unit=r"\micro\watt", scale=1e-6, digits=3)
put("ch03.pd.C", C, unit=r"\pico\farad", scale=1e-12, digits=2)
put("ch03.pd.Tp", T_p, unit=r"\nano\second", scale=1e-9, digits=3)
put("ch03.pd.I", I, unit=r"\micro\ampere", scale=1e-6, digits=2)
put("ch03.pd.lam", lam, unit=r"\nano\metre", scale=1e-9, digits=3)
put("ch03.pd.eta", eta, digits=2)
put("ch03.pd.Rmax", R_max, unit=r"\ampere\per\watt", digits=3)
put("ch03.pd.Vb", V_b, unit=r"\volt", digits=2)
put("ch03.pd.Wdep", W_dep, unit=r"\micro\metre", scale=1e-6, digits=2)
put("ch03.pd.E", E_f, unit=r"\kilo\volt\per\centi\metre", scale=1e5, digits=2)
put("ch03.pd.vsat", v_sat, unit=r"\metre\per\second", digits=2)
put("ch03.pd.Esat", v_sat / mu_n, unit=r"\kilo\volt\per\centi\metre", scale=1e5, digits=2)
put("ch03.pd.ve", v_e, unit=r"\metre\per\second", digits=2, rtol=1e-8)
put("ch03.pd.vh", v_h, unit=r"\metre\per\second", digits=2, rtol=1e-8)
put("ch03.pd.ttre", t_tre, unit=r"\nano\second", scale=1e-9, digits=2, rtol=1e-8)
put("ch03.pd.ttrh", t_trh, unit=r"\nano\second", scale=1e-9, digits=2, rtol=1e-8)
put("ch03.pd.trratiohi", t_trh / (R_L[1] * C), digits=2, rtol=1e-8)
put("ch03.pd.nsi", n_si, digits=4)
put("ch03.pd.Rbare", R_bare, digits=3)
put("ch03.pd.etabare", eta_bare, digits=2)
put("ch03.pd.Rar", R_ar * 100, unit=r"\percent", digits=2)
put("ch03.pd.area", area, unit=r"\square\milli\metre", scale=1e-6, digits=2)
put("ch03.pd.VFD", V_FD, unit=r"\volt", digits=2)
put("ch03.pd.vmin", v_min, unit=r"\volt", digits=2)
put("ch03.pd.Cbuf", C_buf, unit=r"\pico\farad", scale=1e-12, digits=1)
put("ch03.pd.Cprobe", C_probe, unit=r"\pico\farad", scale=1e-12, digits=2)
put("ch03.pd.vfrac", I * R_L[1] / V_b * 100, unit=r"\percent", digits=2)
put("ch03.pd.alpha", alpha_abs, unit=r"\per\centi\metre", scale=1e2, digits=3)
put("ch03.pd.fabs", f_abs, digits=2)
put("ch03.pd.Rratio", R_L[1] / R_L[0], digits=3)
put("ch03.pd.trratio", t_trh / (R_L[0] * C), digits=2, rtol=1e-8)
check(eta < f_abs,
      "ch03_wp2_photodiode: eta < f_abs")
put("ch03.pd.gbw", gbw, unit=r"\kilo\volt\per\second", scale=1e3, digits=3)
for R, k, sc, un in ((50.0, "lo", 1e-9, r"\nano\second"), (10e3, "hi", 1e-9, r"\nano\second")):
    r = res[R]
    put(f"ch03.pd.R{k}", R, unit=r"\ohm", digits=2)
    put(f"ch03.pd.tau{k}", r["tau"], unit=un, scale=sc, digits=3)
    put(f"ch03.pd.tr{k}", r["tr"], unit=un, scale=sc, digits=3)
    put(f"ch03.pd.vss{k}", r["vss"], unit=r"\milli\volt", scale=1e-3, digits=3)
    put(f"ch03.pd.peak{k}", r["peak"], unit=r"\milli\volt", scale=1e-3, digits=3, rtol=1e-7)
    put(f"ch03.pd.err{k}", r["err"], digits=1, bound=1e-10)
    check(r["err"] < 1e-8,
          "ch03_wp2_photodiode: r[\"err\"] < 1e-8")
put("ch03.pd.flo", res[50.0]["f3"], unit=r"\mega\hertz", scale=1e6, digits=3)
put("ch03.pd.fhi", res[10e3]["f3"], unit=r"\kilo\hertz", scale=1e3, digits=3)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.2))
t = np.linspace(0, 3 * T_p, 900)
for a, R in zip(ax, R_L):
    tau = R * C
    v = np.where(t < T_p, I * R * (1 - np.exp(-t / tau)),
                 I * R * (1 - np.exp(-T_p / tau)) * np.exp(-(t - T_p) / tau))
    a.fill_between(t * 1e9, 0, np.where(t < T_p, I * R, 0) * 1e3, color="0.88", lw=0,
                   label=r"$I R_\mathrm{L}$ (ideal)")
    a.plot(t * 1e9, v * 1e3, "k", lw=1.2, label="output voltage")
    a.set_xlabel(r"$t$ / ns"); a.set_ylabel(r"$v$ / mV")
    a.set_title(rf"$R_\mathrm{{L}}$ = {R:g} $\Omega$, $\tau$ = {tau*1e9:g} ns", fontsize=8)
ax[0].legend(frameon=False, fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(figure_path("ch03_photodiode.pdf"))
