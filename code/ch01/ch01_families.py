"""Section 1.6 -- Families of solutions of the charging circuit."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "common"))
import numpy as np
from bookio import put, check, figure_path
from rk4 import rk4_fixed

# BEGIN given
V_s = 5.0          # step source, V (family of the charging circuit)
tau = 1e-3         # time constant R C, s
# END given

# BEGIN solve
# every member v = V_s + A exp(-t/tau) solves tau v' + v = V_s; check one by RK4
t, y = rk4_fixed(lambda t, v: np.array([(V_s - v[0]) / tau]), 4 * tau, [10.0], 400)
err = np.max(np.abs(y[:, 0] - (V_s + (10.0 - V_s) * np.exp(-t / tau))))
# END solve

put("ch01.fam.Vs", V_s, unit=r"\volt", digits=2)
check(err < 1e-6, "check failed: err < 1e-6")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax0 = plt.subplots(1, 1, figsize=(3.35, 2.1))   # printed at 0.62 linewidth
ax = [ax0]
# (a) family and slope field
for tc in np.linspace(0.15, 3.85, 14):           # slope field: short segments
    for vc in np.linspace(0.0, 10.0, 11):
        dt_ = 0.11 / np.sqrt(1 + ((V_s - vc) / 2.6)**2)  # equal display length
        ax[0].plot([tc - dt_, tc + dt_], [vc - (V_s - vc) * dt_, vc + (V_s - vc) * dt_],
                   color="0.6", lw=0.6)
s = np.linspace(0, 4, 200)
for v0 in (0, 2.5, 5, 7.5, 10):
    ax[0].plot(s, V_s + (v0 - V_s) * np.exp(-s), "k-", lw=1.0)
ax[0].set_xlabel(r"$t/\tau$"); ax[0].set_ylabel(r"$v_C$ / V")
ax[0].set_xlim(0, 4); ax[0].set_ylim(-0.3, 10.3)
fig.tight_layout()
fig.savefig(figure_path("ch01_families.pdf"))
