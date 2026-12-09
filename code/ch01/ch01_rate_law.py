"""Section 1.x -- From a rate law to an exponential: many small steps."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check, figure_path

# BEGIN steps
# dy/dt = -y/tau over one time constant, taken as n equal steps in which the
# rate is held at its value at the start of the step
ns = [1, 2, 5, 10, 100, 1000]
y_end = [(1.0 - 1.0 / n)**n for n in ns]          # y(tau)/y0 after n steps
rel = [abs(y - np.exp(-1.0)) / np.exp(-1.0) for y in y_end]
half_life = np.log(2.0)                          # t_1/2 / tau
grow = (1.0 + 1.0 / 1000)**1000                  # growth: (1 + 1/n)^n -> e
# END steps

for n, y, e in zip(ns, y_end, rel):
    put(f"ch01.rate.y{n}", y, digits=4)
    put(f"ch01.rate.err{n}", e, digits=2, rtol=1e-7)
put("ch01.rate.exact", np.exp(-1.0), digits=4)
put("ch01.rate.half", half_life, digits=4)
put("ch01.rate.grow", grow, digits=5)
check(rel[-1] < 1e-3 and rel[-2] < rel[-3], "check failed: rel[-1] < 1e-3 and rel[-2] < rel[-3]")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(figsize=(3.35, 1.85))   # printed at 0.62 linewidth
s = np.linspace(0, 3, 300)
ax.plot(s, np.exp(-s), "k-", lw=1.4, label=r"$\mathrm{e}^{-t/\tau}$")
for n, st, c in ((2, "--", "0.35"), (6, "-.", "0.55")):
    k = np.arange(0, 3 * n + 1)
    yk = (1 - 1 / n)**k
    ax.step(k / n, yk, where="post", ls=st, color=c, lw=1.0,
            label=f"{n} steps per $\\tau$")
    ax.plot(k / n, yk, "o", ms=2.5, color=c)
ax.set_xlabel(r"$t/\tau$")
ax.set_ylabel(r"$y/y_0$")
ax.set_xlim(0, 3); ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=7, handlelength=2.5)
fig.tight_layout()
fig.savefig(figure_path("ch01_rate_law.pdf"))
