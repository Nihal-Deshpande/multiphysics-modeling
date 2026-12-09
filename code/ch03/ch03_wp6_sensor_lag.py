"""Worked Problem 3.6 -- A thermistor in an oven that is ramping: how far behind is the reading?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch02"))
import numpy as np
from scipy.integrate import solve_ivp
from bookio import check, put, figure_path
from odesolvers import dp45

# BEGIN given
d = 1e-3                              # glass bead diameter, m
rho, c, k = 2225.0, 835.0, 1.4        # borosilicate glass (Appendix data)
h = 100.0                             # forced air in the oven, W/(m^2 K)
T_0, rate, t_ramp = 25.0, 2.0, 60.0   # start (degC), ramp (K/s), ramp length (s)
t_end, tol = 120.0, 0.1               # end of the run (s), reading tolerance (K)
k_air = 0.0263                        # air at 300 K (Incropera et al. Table A.4), W/(m K)
sigma_SB = 5.670374419e-8             # Stefan-Boltzmann constant, W/(m^2 K^4)
# END given

# BEGIN solve
L_c = d / 6
Bi = h * L_c / k
tau = rho * c * L_c / h
T_hold = T_0 + rate * t_ramp
oven = lambda t: T_0 + rate * min(t, t_ramp)
f = lambda t, T: (oven(t) - T) / tau
o = dict(method="RK45", rtol=1e-10, atol=1e-10)
s1 = solve_ivp(f, (0, t_ramp), [T_0], dense_output=True, **o)   # split at the corner
s2 = solve_ivp(f, (t_ramp, t_end), [s1.y[0, -1]], dense_output=True, **o)
lag_ramp = T_hold - s1.y[0, -1]                  # oven minus reading at the corner
lag_exact = rate * tau * (1 - np.exp(-t_ramp / tau))
# bounds behind the assumptions
h_min = 2 * k_air / d                            # conduction floor Nu = h d / k_air >= 2
dissip = h * np.pi * d**2                        # dissipation constant h A of the bead, W/K
p_max = 0.1 * tol * dissip                       # self-heating below a tenth of the tolerance
h_rad_max = 4 * sigma_SB * (T_hold + 273.15)**3  # radiation, emissivity <= 1, at the hold
tau_rad = tau * h / (h + h_rad_max)
dlag_rad = lag_exact - rate * tau_rad * (1 - np.exp(-t_ramp / tau_rad))
t_settle = tau * np.log(lag_ramp / tol)          # after the corner, to within tol
# the same run at a loose tolerance with the Dormand-Prince solver of Chapter 2:
# once in one piece, stepping over the corner, once split at the corner
loose = 1e-4
end_exact = T_hold - lag_exact * np.exp(-(t_end - t_ramp) / tau)
ta, ya, nf_one, rej_one = dp45(lambda t, y: f(t, y), t_end, [T_0], loose, loose)
tb, yb, nf_a, rej_a = dp45(lambda t, y: f(t, y), t_ramp, [T_0], loose, loose)
tc, yc, nf_b, rej_b = dp45(lambda t, y: f(t + t_ramp, y), t_end - t_ramp, yb[-1], loose, loose)
err_one = abs(ya[-1][0] - end_exact)
err_split = abs(yc[-1][0] - end_exact)
nf_split, rej_split = nf_a + nf_b, rej_a + rej_b
# END solve

put("ch03.lag.d", d, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch03.lag.h", h, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch03.lag.Tzero", T_0, unit=r"\degreeCelsius", digits=2)
put("ch03.lag.rate", rate, unit=r"\kelvin\per\second", digits=2)
put("ch03.lag.tramp", t_ramp, unit=r"\second", digits=2)
put("ch03.lag.Thold", T_hold, unit=r"\degreeCelsius", digits=3)
put("ch03.lag.tol", tol, unit=r"\kelvin", digits=1)
put("ch03.lag.Bi", Bi, digits=2)
put("ch03.lag.hmin", h_min, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch03.lag.dissip", dissip, unit=r"\milli\watt\per\kelvin", scale=1e-3, digits=2)
put("ch03.lag.pmax", p_max, unit=r"\micro\watt", scale=1e-6, digits=2)
put("ch03.lag.hradmax", h_rad_max, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch03.lag.dlagrad", dlag_rad, unit=r"\kelvin", digits=2)
put("ch03.lag.tau", tau, unit=r"\second", digits=3)
put("ch03.lag.lag", lag_ramp, unit=r"\kelvin", digits=3, rtol=1e-8)
put("ch03.lag.tsettle", t_settle, unit=r"\second", digits=3, rtol=1e-7)
put("ch03.lag.loose", loose, digits=1)
put("ch03.lag.errone", err_one, unit=r"\kelvin", digits=2, rtol=1e-6)
put("ch03.lag.errsplit", err_split, unit=r"\kelvin", digits=2, rtol=1e-4, atol=1e-12)
put("ch03.lag.errratio", err_one / err_split, digits=2, rtol=1e-3)
put("ch03.lag.nfone", nf_one, fixed=0)
put("ch03.lag.rejone", rej_one, fixed=0)
put("ch03.lag.nfsplit", nf_split, fixed=0)
put("ch03.lag.rejsplit", rej_split, fixed=0)
check(abs(lag_ramp - lag_exact) < 1e-8 and err_split < err_one,
      "ch03_wp6_sensor_lag: abs(lag_ramp - lag_exact) < 1e-8 and err_split < err_one")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.2))
t1 = np.linspace(0, t_ramp, 300); t2 = np.linspace(t_ramp, t_end, 300)
ax[0].plot(np.r_[t1, t2], [oven(t) for t in np.r_[t1, t2]], color="0.55", lw=1.0, label="oven")
ax[0].plot(np.r_[t1, t2], np.r_[s1.sol(t1)[0], s2.sol(t2)[0]], "k", lw=1.2, label="thermistor")
ax[0].set_xlabel(r"$t$ / s"); ax[0].set_ylabel(r"$T$ / $^\circ$C")
ax[0].set_title("(a) oven and reading", fontsize=8); ax[0].legend(frameon=False, fontsize=7)
tt = np.r_[t1, t2]
err = np.array([oven(t) for t in tt]) - np.r_[s1.sol(t1)[0], s2.sol(t2)[0]]
ax[1].plot(tt, err, "k", lw=1.2)
ax[1].axhline(rate * tau, color="0.6", ls="--", lw=0.8)
ax[1].text(80, rate * tau - 0.7, r"rate $\times\ \tau$", fontsize=7)
ax[1].set_xlabel(r"$t$ / s"); ax[1].set_ylabel("oven minus reading / K")
ax[1].set_title("(b) the lag", fontsize=8)
fig.tight_layout()
fig.savefig(figure_path("ch03_sensor_lag.pdf"))
