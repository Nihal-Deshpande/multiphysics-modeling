"""Figure 2.x -- Errors against step size on log-log axes (figure only)."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "common"))
sys.path.insert(0, str(here.parent / "ch01"))
import numpy as np
import bookio
bookio._RESULTS = None                       # this script prints no book numbers
from bookio import figure_path
from euler import euler_fixed
from rk4 import rk4_fixed
import matplotlib.pyplot as plt

V_s, R, C = 5.0, 10e3, 100e-9               # the RC circuit of Worked Problem 2.1
tau = R * C
f = lambda t, y: np.array([(V_s - y[0]) / tau])
Ns = np.array([10, 20, 40, 80, 160, 320, 640])
dt = 5 * tau / Ns
err_e, err_r, err_t = [], [], []
for N in Ns:
    t, y = euler_fixed(f, 5 * tau, [0.0], N)
    err_e.append(np.max(np.abs(y[:, 0] - V_s * (1 - np.exp(-t / tau)))))
    t, y = rk4_fixed(f, 5 * tau, [0.0], N)
    err_r.append(np.max(np.abs(y[:, 0] - V_s * (1 - np.exp(-t / tau)))))
    t = np.linspace(0, 5 * tau, N + 1)      # trapezoidal rule on the resistor heat
    i = V_s / R * np.exp(-t / tau)
    E = 0.5 * C * V_s**2 * (1 - np.exp(-10))
    err_t.append(abs(np.trapezoid(R * i**2, t) - E) / E)
err_e, err_r, err_t = map(np.array, (err_e, err_r, err_t))
err_e, err_r = err_e / V_s, err_r / V_s      # relative to the source voltage

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
fig, ax = plt.subplots(figsize=(4.2, 3.0))
hs = dt / tau
ax.loglog(hs, err_e, "ko-", ms=3.5, mfc="white", lw=0.8, label="explicit Euler (ODE)")
ax.loglog(hs, err_t, "ks-", ms=3.5, mfc="0.6", lw=0.8, label="trapezoidal rule (integral)")
ax.loglog(hs, err_r, "k^-", ms=3.5, mfc="k", lw=0.8, label="RK4 (ODE)")
for q, e, lab in [(1, err_e, "1"), (2, err_t, "2"), (4, err_r, "4")]:
    ref = 0.3 * e[-1] * (hs / hs[-1])**q      # reference line, a little below the data
    ax.loglog(hs, ref, ":", color="0.5", lw=0.8)
    ax.text(hs[-1] / 1.15, ref[-1], f"slope {lab}", fontsize=7, va="center", ha="right")
ax.set_xlabel(r"step size $\Delta t/\tau$")
ax.set_ylabel(r"relative error")
ax.set_xlim(hs[-1] / 6, hs[0] * 1.5)
ax.legend(loc="upper left", fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(figure_path("ch02_convergence.pdf"))
