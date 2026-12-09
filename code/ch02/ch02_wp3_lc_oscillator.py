"""Worked Problem 2.3 -- Two coupled ODEs: the LC tank of an NFC tag (simple harmonic motion)."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "common"))
sys.path.insert(0, str(here.parent / "ch01"))
import numpy as np
from bookio import put, figure_path, check
from euler import euler_fixed
from rk4 import rk4_fixed

# BEGIN given
f_c = 13.56e6     # reader carrier frequency (ISO/IEC 14443, 15693), Hz
L = 2.0e-6        # inductance of the tag's printed loop antenna, H
C = 1.0 / ((2.0 * np.pi * f_c)**2 * L)   # tuning capacitance that puts f_0 on f_c, F
v_0 = 1.0         # voltage on the tank when the reader pauses, V (current zero)
n_periods = 5     # length of the run, in periods
# END given

# BEGIN solve
omega_0 = 1.0 / np.sqrt(L * C)                 # rad/s
T_p = 2.0 * np.pi / omega_0                    # period, s

def rhs(t, y):                                 # y = [v, i]; i flows out of C into L
    v, i = y
    return np.array([-i / C, v / L])

def energy(y):                                 # stored energy, J
    return 0.5 * C * y[:, 0]**2 + 0.5 * L * y[:, 1]**2

E_0 = 0.5 * C * v_0**2

# Euler, 100 steps per period: the energy grows by (1 + (omega_0 dt)^2) per step
n_e = 100
t, y_e = euler_fixed(rhs, n_periods * T_p, [v_0, 0.0], n_periods * n_e)
gain_num = energy(y_e)[-1] / E_0
dt = T_p / n_e
gain_theory = (1.0 + (omega_0 * dt)**2)**(n_periods * n_e)

# RK4 on three grids: max error in v over the run, and the energy left at the end
errs = []
for n_rk in [20, 40, 80]:
    t, y_r = rk4_fixed(rhs, n_periods * T_p, [v_0, 0.0], n_periods * n_rk)
    errs.append(np.max(np.abs(y_r[:, 0] - v_0 * np.cos(omega_0 * t))))
    if n_rk == 20:
        drift_rk = energy(y_r)[-1] / E_0 - 1.0
errs = np.array(errs)
p_rk = np.log2(errs[:-1] / errs[1:])
# END solve

put("ch02.lc.fc", f_c, unit=r"\mega\hertz", scale=1e6, digits=4)
put("ch02.lc.L", L, unit=r"\micro\henry", scale=1e-6, digits=2)
put("ch02.lc.C", C, unit=r"\pico\farad", scale=1e-12, digits=3)
put("ch02.lc.vzero", v_0, unit=r"\volt", digits=2)
put("ch02.lc.periods", n_periods, fixed=0)
put("ch02.lc.fzero", omega_0 / (2 * np.pi), unit=r"\mega\hertz", scale=1e6, digits=4)
put("ch02.lc.Tp", T_p, unit=r"\nano\second", scale=1e-9, digits=4)
put("ch02.lc.Ezero", E_0, unit=r"\pico\joule", scale=1e-12, digits=3)
put("ch02.lc.neuler", n_e, fixed=0)
put("ch02.lc.gainnum", gain_num, digits=4, rtol=1e-8)
put("ch02.lc.gaintheory", gain_theory, digits=4)
for n_rk, e in zip([20, 40, 80], errs):
    put(f"ch02.lc.err{n_rk}", e, unit=r"\milli\volt", scale=1e-3, digits=3, rtol=1e-6)
for n_rk, q in zip([40, 80], p_rk):
    put(f"ch02.lc.p{n_rk}", q, fixed=2, rtol=1e-5)
put("ch02.lc.driftrk", drift_rk, digits=2, rtol=1e-6)
check(abs(omega_0 / (2 * np.pi) / f_c - 1.0) < 1e-12, "ch02_wp3_lc_oscillator.py: tank tuned to the carrier")
check(abs(gain_num / gain_theory - 1.0) < 1e-10, "ch02_wp3_lc_oscillator.py: Euler's growth is exact theory")
check(abs(p_rk[-1] - 4.0) < 0.1, "ch02_wp3_lc_oscillator.py: RK4 is fourth order")

# Library defaults (rtol 1e-3, atol 1e-6) on the tank in scaled form,
# y1' = -y2, y2' = y1 (time in units of 1/omega_0): the global error grows with
# the number of periods. Python uses solve_ivp RK45; the .m twin uses ode45,
# whose error norm differs (max norm), so the twins agree only in magnitude.
from scipy.integrate import solve_ivp
def_errs = []
for n_per in (5, 50):
    sol = solve_ivp(lambda t, y: [-y[1], y[0]], (0.0, 2 * np.pi * n_per), [1.0, 0.0])
    def_errs.append(np.max(np.abs(sol.y[0] - np.cos(sol.t))))
put("ch02.lc.deffive", def_errs[0], digits=1, order=True)
put("ch02.lc.deffifty", def_errs[1], digits=1, order=True)
check(def_errs[1] > 5 * def_errs[0], "ch02_wp3_lc_oscillator.py: the error accumulates")

# figure (Python only): phase portrait, Euler spirals out, RK4 stays on the circle
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
t, y_r = rk4_fixed(rhs, n_periods * T_p, [v_0, 0.0], n_periods * 20)
fig, ax = plt.subplots(1, 2, figsize=(5.3, 2.8))
i_s = np.sqrt(L / C)                          # scale current to volts: i sqrt(L/C)
th = np.linspace(0, 2 * np.pi, 400)
ax[0].plot(v_0 * np.cos(th), v_0 * np.sin(th), "k-", lw=1.6, label="exact")
ax[0].plot(y_e[:, 0], y_e[:, 1] * i_s, color="0.55", lw=0.7, label="Euler, 100 steps/period")
ax[0].plot(y_r[::2, 0], y_r[::2, 1] * i_s, "o", ms=2.2, mfc="white", mec="k", mew=0.6,
           label="RK4, 20 steps/period")
ax[0].set_aspect("equal")
ax[0].set_xlabel(r"$v_C$ / V")
ax[0].set_ylabel(r"$i\,\sqrt{L/C}$ / V")
ax[0].set_title("(a) phase portrait", fontsize=8)
t_e = np.linspace(0, n_periods * T_p, n_periods * n_e + 1)
ax[1].plot(t_e / T_p, energy(y_e) / E_0, color="0.55", lw=1.0, label="Euler")
ax[1].plot(t / T_p, energy(y_r) / E_0, "k-", lw=1.0, label="RK4")
ax[1].set_xlabel(r"$t / T_\mathrm{p}$")
ax[1].set_ylabel(r"$E / E_0$")
ax[1].legend(loc="upper left", fontsize=6, frameon=False)
ax[1].set_title("(b) stored energy", fontsize=8)
h0, l0 = ax[0].get_legend_handles_labels()
fig.legend(h0, l0, loc="lower center", ncol=3, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(figure_path("ch02_lc_phase.pdf"))
