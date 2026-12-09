"""Section 2.3 -- Taylor series: finite differences, their order, and the round-off floor."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "common"))
import numpy as np
from bookio import put, figure_path, check

# BEGIN fd
f, x0 = np.exp, 1.0                       # test function and point; f' = f'' = e
exact = np.exp(1.0)

def forward(dx):   return (f(x0 + dx) - f(x0)) / dx                   # order 1
def central(dx):   return (f(x0 + dx) - f(x0 - dx)) / (2 * dx)        # order 2
def second(dx):    return (f(x0 + dx) - 2 * f(x0) + f(x0 - dx)) / dx**2   # f'', order 2

dxs = 0.1 / 2.0**np.arange(4)             # 0.1, 0.05, 0.025, 0.0125
err_f = np.abs(forward(dxs) - exact) / exact
err_c = np.abs(central(dxs) - exact) / exact
err_2 = np.abs(second(dxs) - exact) / exact
p_f, p_c, p_2 = (np.log2(e[-2] / e[-1]) for e in (err_f, err_c, err_2))

# round-off floor: sweep the step down to 1e-14
sweep = 10.0**np.arange(-1.0, -14.01, -0.25)
ef = np.abs(forward(sweep) - exact) / exact
ec = np.abs(central(sweep) - exact) / exact
eps = np.finfo(float).eps
dx_best_f = np.sqrt(2 * eps)              # minimises dx/2 + eps/dx (f = f'' here)
dx_best_c = (1.5 * eps)**(1 / 3)          # minimises dx^2/6 + eps/(2 dx)
model_f = np.sqrt(2 * eps)                # model error at the best forward step
model_c = 0.5 * (1.5 * eps)**(2 / 3)      # model error at the best central step
# leading Taylor terms dx/2 and dx^2/6 against the measured errors
dev_f = np.max(np.abs(err_f / (dxs / 2) - 1))
dev_c = np.max(np.abs(err_c / (dxs**2 / 6) - 1))
noise_tc = 0.05                           # thermocouple noise of the example, K
# END fd

for name, e in (("fwd", err_f), ("cen", err_c), ("sec", err_2)):
    put(f"ch02.taylor.{name}first", e[0], digits=3, rtol=1e-6)
    put(f"ch02.taylor.{name}last", e[-1], digits=3, rtol=1e-5)
put("ch02.taylor.pfwd", p_f, fixed=2, rtol=1e-6)
put("ch02.taylor.pcen", p_c, fixed=2, rtol=1e-6)
put("ch02.taylor.psec", p_2, fixed=2, rtol=1e-5)
put("ch02.taylor.dxbestf", dx_best_f, digits=1)
put("ch02.taylor.dxbestc", dx_best_c, digits=1)
put("ch02.taylor.modelf", model_f, digits=2)
put("ch02.taylor.modelc", model_c, digits=2)
put("ch02.taylor.devmax", max(dev_f, dev_c), unit=r"\percent", scale=0.01,
    digits=1, rtol=1e-6)
put("ch02.taylor.noise", noise_tc, unit=r"\kelvin", digits=1)
put("ch02.taylor.minf", ef.min(), digits=1, rtol=0.5)
put("ch02.taylor.minc", ec.min(), digits=1, rtol=0.5)
put("ch02.taylor.tinyf", ef[-1], digits=1, rtol=0.5)
check(abs(p_f - 1) < 0.05 and abs(p_c - 2) < 0.01 and abs(p_2 - 2) < 0.01, "ch02_taylor.py: abs(p_f - 1) < 0.05 and abs(p_c - 2) < 0.01 and abs(p_2 - 2) < 0.01")
check(ec.min() < 1e-9 < ef.min() < 1e-7, "ch02_taylor.py: central beats forward at its best step")
check(ef[-1] > 1e3 * ef.min(), "ch02_taylor.py: too small a step is far worse")

# figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(figsize=(4.2, 3.0))
ax.loglog(sweep, ef, "ko-", ms=3, mfc="white", lw=0.8, label="forward difference")
ax.loglog(sweep, ec, "k^-", ms=3, mfc="k", lw=0.8, label="central difference")
ax.loglog(sweep, sweep / 2, ":", color="0.5", lw=0.8)
ax.loglog(sweep, sweep**2 / 6, "--", color="0.5", lw=0.8)
ax.loglog(sweep, eps / sweep, "-.", color="0.5", lw=0.8)
ax.loglog(sweep, eps / (2 * sweep), "-.", color="0.75", lw=0.8)
ax.text(1e-4, 3e-3, r"$\Delta x/2$", fontsize=7)
ax.text(2e-3, 2e-8, r"$\Delta x^2/6$", fontsize=7)
ax.text(3e-13, 2e-3, r"$\varepsilon_\mathrm{mach}/\Delta x$", fontsize=7)
ax.text(3e-13, 2e-5, r"$\varepsilon_\mathrm{mach}/(2\Delta x)$", fontsize=7)
for d in (dx_best_f, dx_best_c):
    ax.axvline(d, color="0.75", lw=0.6)
ax.set_xlabel(r"step $\Delta x$")
ax.set_ylabel("relative error of $f'(1)$, $f = \\mathrm{e}^x$")
ax.set_ylim(1e-12, 1e1)
ax.legend(loc="lower left", fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(figure_path("ch02_fd_error.pdf"))
