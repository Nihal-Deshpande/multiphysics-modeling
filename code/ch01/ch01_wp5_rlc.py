"""Worked Problem 1.5 -- Series RLC step response and its analogues (electrical)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check
from rk4 import rk4_fixed

# BEGIN given
V_s = 5.0         # source voltage switched on at t = 0, V
R = 100.0         # resistance, ohm
L = 10e-3         # inductance, H
C = 100e-9        # capacitance, F
m_car = 250.0     # mechanical twin: sprung mass, kg
k_car = 25.0e3    # mechanical twin: spring stiffness, N/m
F_car = 500.0     # mechanical twin: force step, N
# END given

# BEGIN solve
omega_0 = 1.0 / np.sqrt(L * C)                 # natural angular frequency, rad/s
zeta = R / 2.0 * np.sqrt(C / L)                # damping ratio (-)
omega_d = omega_0 * np.sqrt(1.0 - zeta**2)     # damped angular frequency, rad/s
t_peak = np.pi / omega_d                       # time of the first peak, s
overshoot = np.exp(-np.pi * zeta / np.sqrt(1.0 - zeta**2))
v_peak = V_s * (1.0 + overshoot)               # exact peak capacitor voltage, V

# method B: integrate L di/dt + R i + v = V_s, C dv/dt = i with RK4; the
# resistor heat E_R is a third state, dE_R/dt = R i^2, stepped by the same RK4
def rhs(t, y):                                 # y = [v, i, E_R]
    v, i, E_R = y
    return np.array([i / C, (V_s - R * i - v) / L, R * i**2])

n_per = 40                                     # steps per damped period
n_periods = 20                                 # length of the run, damped periods
T_d = 2.0 * np.pi / omega_d
t, y = rk4_fixed(rhs, n_periods * T_d, [0.0, 0.0, 0.0], n_periods * n_per)
v, i = y[:, 0], y[:, 1]
v_peak_rk4 = y[n_per // 2, 0]                  # t_peak = T_d / 2 is a grid point
err_peak = (v_peak_rk4 - v_peak) / v_peak

# energy balance over the run: source = resistor + stored in L and C;
# the source delivers V_s times the charge it moved, V_s C v(end)
E_source = V_s * C * v[-1]
E_R = y[-1, 2]
E_stored = 0.5 * C * v[-1]**2 + 0.5 * L * i[-1]**2
balance = (E_source - E_R - E_stored) / E_source

# mechanical twin with the same zeta, driven by a force step
b_car = 2.0 * zeta * np.sqrt(k_car * m_car)    # damping coefficient, N s/m
f0_car = np.sqrt(k_car / m_car) / (2 * np.pi)  # natural frequency, Hz
tp_car = np.pi / (np.sqrt(k_car / m_car) * np.sqrt(1.0 - zeta**2))   # peak time, s
x_static = F_car / k_car                       # static deflection, m
x_peak = x_static * (1.0 + overshoot)          # first peak, m
slow = omega_0 / np.sqrt(k_car / m_car)        # ratio of the time scales
# END solve

put("ch01.rlc.Vs", V_s, unit=r"\volt", digits=2)
put("ch01.rlc.R", R, unit=r"\ohm", digits=3)
put("ch01.rlc.L", L, unit=r"\milli\henry", scale=1e-3, digits=2)
put("ch01.rlc.C", C, unit=r"\nano\farad", scale=1e-9, digits=3)
put("ch01.rlc.omegazero", omega_0, unit=r"\radian\per\second", digits=3)
put("ch01.rlc.fzero", omega_0 / (2 * np.pi), unit=r"\kilo\hertz", scale=1e3, digits=3)
put("ch01.rlc.zeta", zeta, digits=3)
put("ch01.rlc.tpeak", t_peak, unit=r"\micro\second", scale=1e-6, digits=3)
put("ch01.rlc.overshoot", overshoot, unit=r"\percent", scale=1e-2, digits=3)
put("ch01.rlc.vpeak", v_peak, unit=r"\volt", digits=3)
put("ch01.rlc.vpeakrk", v_peak_rk4, unit=r"\volt", digits=5, rtol=1e-8)
put("ch01.rlc.errpeak", abs(err_peak), digits=2, atol=1e-12)
put("ch01.rlc.nper", n_per, digits=2)
put("ch01.rlc.nperiods", n_periods, digits=2)
put("ch01.rlc.Rcrit", 2.0 * np.sqrt(L / C), unit=r"\ohm", digits=3)
put("ch01.rlc.peakratio", overshoot**2, digits=3)
put("ch01.rlc.mcar", m_car, unit=r"\kilo\gram", digits=2)
put("ch01.rlc.kcar", k_car, unit=r"\kilo\newton\per\metre", scale=1e3, digits=2)
put("ch01.rlc.Fcar", F_car, unit=r"\newton", digits=3)
put("ch01.rlc.bcar", b_car, unit=r"\newton\second\per\metre", digits=3)
put("ch01.rlc.fcar", f0_car, unit=r"\hertz", digits=3)
put("ch01.rlc.tpcar", tp_car, unit=r"\second", digits=3)
put("ch01.rlc.xstatic", x_static, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch01.rlc.xpeak", x_peak, unit=r"\milli\metre", scale=1e-3, digits=3)
put("ch01.rlc.slow", slow, digits=3)
put("ch01.rlc.Esource", E_source, unit=r"\micro\joule", scale=1e-6, digits=4, rtol=1e-7)
put("ch01.rlc.balance", abs(balance), digits=2, atol=1e-12)

# validation: the build stops if a check fails
check(abs(balance) < 1e-5, "balance check failed")
check(abs(err_peak) < 1e-5, "RK4 peak differs from the exact peak")

# figure (Python only): RK4 against the exact response, with the decay envelope
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bookio import figure_path
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
t_ex = np.linspace(0, 6 * T_d, 1200)
v_ex = V_s * (1 - np.exp(-zeta * omega_0 * t_ex)
              * (np.cos(omega_d * t_ex) + zeta / np.sqrt(1 - zeta**2) * np.sin(omega_d * t_ex)))
env = np.exp(-zeta * omega_0 * t_ex) / np.sqrt(1 - zeta**2)
fig, ax = plt.subplots(figsize=(4.35, 1.85), constrained_layout=True)   # printed at 0.8 linewidth
ax.plot(t_ex * 1e6, v_ex, "k", lw=1.0, label="exact")
sel = slice(0, 6 * n_per + 1, 2)
ax.plot(t[sel] * 1e6, v[sel], "o", ms=3, mfc="white", mec="k", mew=0.7,
        label="RK4 (every 2nd step shown)")
ax.plot(t_ex * 1e6, V_s * (1 + env), "k:", lw=0.8, label="decay envelope")
ax.plot(t_ex * 1e6, V_s * (1 - env), "k:", lw=0.8)
ax.axhline(V_s, color="0.6", lw=0.6)
ax.set(xlabel=r"time $t$ / $\mu$s", ylabel=r"capacitor voltage $v_C$ / V",
       xlim=(0, t_ex[-1] * 1e6), ylim=(-0.2, 9))
ax.legend(frameon=False, loc="upper right", fontsize=7, handlelength=2.5)
fig.savefig(figure_path("ch01_rlc_response.pdf"))
