"""Worked Problem 2.7 -- Eight fixed-step methods and an adaptive solver on one filter."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "common"))
import numpy as np
from bookio import put, figure_path, check
from odesolvers import ode_fixed, dp45, EXPLICIT, IMPLICIT

# BEGIN given
tau = 1e-3         # RC time constant, s
V_m = 1.0          # sine source amplitude, V
f_s = 200.0        # source frequency, Hz
t_end = 5e-3       # one period of the source, s
# END given

# BEGIN solve
w = 2 * np.pi * f_s
wt = w * tau
A = V_m * wt / (1 + wt**2)
def exact(t):
    return V_m / np.sqrt(1 + wt**2) * np.sin(w * t - np.arctan(wt)) + A * np.exp(-t / tau)
f = lambda t, y: (V_m * np.sin(w * t) - y) / tau
J = lambda t, y: np.array([[-1.0 / tau]])

methods = ["euler", "backward_euler", "heun", "midpoint", "crank_nicolson",
           "ab2", "bdf2", "rk4"]
calls = {"euler": 1, "backward_euler": 1, "heun": 2, "midpoint": 2,
         "crank_nicolson": 1, "ab2": 1, "bdf2": 1, "rk4": 4}   # f calls per step
grids = [25, 50, 100, 200, 400]
err = {}
for m in methods:
    e = []
    for n in grids:
        t, y = ode_fixed(m, f, J, t_end, [0.0], n)
        e.append(np.max(np.abs(y[:, 0] - exact(t))))
    err[m] = np.array(e)
order = {m: np.log2(err[m][-2] / err[m][-1]) for m in methods}

# amplification factor G(z) of one step on dy/dt = lambda y, z = lambda dt
z = -3.0
G = {"euler": 1 + z, "heun": 1 + z + z**2 / 2,
     "rk4": 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24,
     "backward_euler": 1 / (1 - z), "crank_nicolson": (1 + z / 2) / (1 - z / 2)}
# stability limit of RK4 on the negative real axis: |G(z)| = 1
g4 = lambda x: 1 + x + x**2 / 2 + x**3 / 6 + x**4 / 24 - 1
lo, hi = -3.0, -2.0
for _ in range(60):
    mid = (lo + hi) / 2
    if g4(lo) * g4(mid) <= 0:
        hi = mid
    else:
        lo = mid
z_rk4 = (lo + hi) / 2

# Crank-Nicolson is not the average of the forward and backward Euler results
G_avg = lambda x: 0.5 * ((1 + x) + 1 / (1 - x))       # mean of the FE and BE results
G_one = {"exp": np.exp(-1.0), "cn": (1 - 0.5) / (1 + 0.5), "avg": G_avg(-1.0)}
lo, hi = -4.0, -3.0                                    # |G_avg| = 1 where G_avg = -1
for _ in range(60):
    mid = (lo + hi) / 2
    if (G_avg(lo) + 1) * (G_avg(mid) + 1) <= 0:
        hi = mid
    else:
        lo = mid
z_avg = (lo + hi) / 2

# BDF of order k: rho(zeta)/sigma(zeta) = sum_j (1 - 1/zeta)^j / j (boundary locus)
theta = np.linspace(1e-6, np.pi, 200001)
w_b = 1 - np.exp(-1j * theta)
alpha_bdf = {}
for k in range(3, 7):
    zb = sum(w_b**j / j for j in range(1, k + 1))
    left = zb.real < 0
    alpha_bdf[k] = np.degrees(np.min(np.arctan2(np.abs(zb.imag[left]), -zb.real[left])))
# root condition: zeta^k * sum_j (1 - 1/zeta)^j / j = sum_j (zeta - 1)^j zeta^(k-j) / j
def bdf_rho(k):
    c = np.zeros(k + 1)
    for j in range(1, k + 1):
        c += np.polymul(np.poly(np.ones(j)),
                        np.r_[1.0, np.zeros(k - j)]) / j
    return c
rho_max = {k: np.max(np.abs(np.roots(bdf_rho(k)))) for k in (6, 7)}

# adaptive Dormand-Prince 5(4) at four tolerances
tols = [1e-3, 1e-5, 1e-7, 1e-9]
dp = []
for tol in tols:
    ts, ys, nfev, rej = dp45(f, t_end, [0.0], tol, tol)
    dp.append((nfev, rej, len(ts) - 1, np.max(np.abs(ys[:, 0] - exact(ts)))))
# END solve

put("ch02.meth.tau", tau, unit=r"\milli\second", scale=1e-3, digits=2)
put("ch02.meth.f", f_s, unit=r"\hertz", digits=3)
put("ch02.meth.tend", t_end, unit=r"\milli\second", scale=1e-3, digits=2)
for m in methods:
    key = m.replace("_", "")
    put(f"ch02.meth.{key}.e100", err[m][2], unit=r"\volt", digits=2, rtol=1e-5)
    put(f"ch02.meth.{key}.p", order[m], fixed=2, rtol=1e-5)
for m, g in G.items():
    put(f"ch02.meth.G.{m.replace('_', '')}", g, fixed=3, atol=1e-12)
put("ch02.meth.zrkfour", z_rk4, fixed=3, rtol=1e-9)
put("ch02.meth.zrkfourabs", -z_rk4, digits=3, rtol=1e-9)
for name, g in G_one.items():
    put(f"ch02.meth.Gone.{name}", g, fixed=3, rtol=1e-12)
put("ch02.meth.zavg", z_avg, fixed=3, rtol=1e-9)
put("ch02.meth.Gavgten", G_avg(-10.0), digits=3, rtol=1e-12)
check(abs(z_avg - (-1 - np.sqrt(5))) < 1e-12, "ch02_wp7_methods.py: the limit is -1 - sqrt(5)")
for tol, (nfev, rej, nst, e) in zip(tols, dp):
    k = f"{-int(round(np.log10(tol)))}"
    put(f"ch02.meth.dp.nfev{k}", nfev, fixed=0)
    put(f"ch02.meth.dp.rej{k}", rej, fixed=0)
    put(f"ch02.meth.dp.steps{k}", nst, fixed=0)
    put(f"ch02.meth.dp.err{k}", e, unit=r"\volt", digits=2, rtol=1e-4)
theory = {"euler": 1, "backward_euler": 1, "heun": 2, "midpoint": 2,
          "crank_nicolson": 2, "ab2": 2, "bdf2": 2, "rk4": 4}
pdev = max(abs(order[m] / theory[m] - 1) for m in methods)
put("ch02.meth.pdevmax", pdev, unit=r"\percent", scale=0.01, digits=1, rtol=1e-4)
put("ch02.meth.ratioheuncn", err["heun"][2] / err["crank_nicolson"][2], digits=2, rtol=1e-5)
put("ch02.meth.ratioabcn", err["ab2"][2] / err["crank_nicolson"][2], digits=2, rtol=1e-5)
for k, a in alpha_bdf.items():
    put(f"ch02.meth.alphabdf{k}", a, unit=r"\degree", fixed=1, rtol=1e-5)
put("ch02.meth.bdfsevenroot", rho_max[7], fixed=3, rtol=1e-9)
check(abs(rho_max[6] - 1) < 1e-9 < rho_max[7] - 1, "ch02_wp7_methods.py: BDF6 zero-stable, BDF7 not")
put("ch02.meth.dp.costfactor", 100**(1 / 5), digits=2)
nf = np.array([d[0] for d in dp], dtype=float)
put("ch02.meth.dp.growth", np.exp(np.mean(np.log(nf[1:] / nf[:-1]))), digits=2, rtol=1e-9)
put("ch02.meth.dp.rejmax", max(d[1] for d in dp), fixed=0)
check(abs(order["euler"] - 1) < 0.1 and abs(order["rk4"] - 4) < 0.2, "ch02_wp7_methods.py: abs(order['euler'] - 1) < 0.1 and abs(order['rk4'] - 4) < 0.2")
check(abs(order["crank_nicolson"] - 2) < 0.1 and abs(order["bdf2"] - 2) < 0.1, "ch02_wp7_methods.py: abs(order['crank_nicolson'] - 2) < 0.1 and abs(order['bdf2'] - 2) < 0.1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax0 = plt.subplots(figsize=(4.2, 2.8))
ax = [ax0]
marks = {"euler": "o-", "backward_euler": "s-", "heun": "^-", "midpoint": "v-",
         "crank_nicolson": "D-", "ab2": "<-", "bdf2": ">-", "rk4": "x-"}
names = {"euler": "Euler", "backward_euler": "backward Euler", "heun": "Heun",
         "midpoint": "midpoint", "crank_nicolson": "Crank\u2013Nicolson", "ab2": "AB2",
         "bdf2": "BDF2", "rk4": "RK4"}
for i, m in enumerate(methods):
    ax[0].loglog(np.array(grids) * calls[m], err[m], marks[m], ms=2.8, lw=0.7,
                 color=str(0.08 * i), mfc="white", label=names[m])
ax[0].loglog([d[0] for d in dp], [d[3] for d in dp], "k*--", ms=6, lw=0.8,
             label="DP 5(4), adaptive")
ax[0].set_xlabel("calls of $f$"); ax[0].set_ylabel("max error / V")
ax[0].legend(frameon=False, fontsize=7, ncol=2, loc="lower left", handlelength=2.5)
fig.tight_layout()
fig.savefig(figure_path("ch02_methods.pdf"))

fig, ax1 = plt.subplots(figsize=(3.6, 3.0))
ax = [None, ax1]
x = np.linspace(-3.5, 2.2, 400); yv = np.linspace(-3.2, 3.2, 400)
X, Y = np.meshgrid(x, yv); Z = X + 1j * Y
for Gz, st, lab in ((1 + Z, "-", "Euler"), (1 + Z + Z**2 / 2, "--", "RK2"),
                    (1 + Z + Z**2 / 2 + Z**3 / 6 + Z**4 / 24, "-.", "RK4"),
                    (1 / (1 - Z), ":", "backward Euler")):
    cs = ax[1].contour(X, Y, np.abs(Gz), levels=[1.0], colors="k", linestyles=st, linewidths=0.9)
    ax[1].plot([], [], "k", ls=st, lw=0.9, label=lab)
ax[1].axvline(0, color="0.35", lw=2.2, ls=(0, (4, 2)), label="Crank\u2013Nicolson")
ax[1].axhline(0, color="0.8", lw=0.5)
ax[1].set_aspect("equal")
ax[1].set_xlabel(r"Re $\lambda\Delta t$"); ax[1].set_ylabel(r"Im $\lambda\Delta t$")
ax[1].legend(frameon=True, framealpha=1, edgecolor="none", fontsize=7, loc="lower left", handlelength=2.5)
fig.tight_layout()
fig.savefig(figure_path("ch02_stability.pdf"))
