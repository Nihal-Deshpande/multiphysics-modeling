"""Figures 1.6 and 1.7 -- four physics, one curve.

Figure-only script: it prints no numbers into the book, so it has no
MATLAB/Octave twin. The data come from the same givens as the worked
problems (imported from their scripts so they cannot drift apart).
"""
import sys
import runpy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bookio
from bookio import figure_path
from first_order import first_order_response

bookio._RESULTS = None       # re-running the problems must not record twice
here = Path(__file__).resolve().parent
rc = runpy.run_path(str(here / "ch01_wp1_rc_charging.py"))
mug = runpy.run_path(str(here / "ch01_wp2_mug_cooling.py"))
gl = runpy.run_path(str(here / "ch01_wp3_glass_absorption.py"))
pc = runpy.run_path(str(here / "ch01_wp4_photoconductor.py"))

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8,
                     "font.family": "serif", "mathtext.fontset": "cm"})

# ---- Figure 1.6: the four responses in their own units -------------------
fig, ax = plt.subplots(2, 2, figsize=(4.85, 3.1), constrained_layout=True)  # printed at 0.9 linewidth
t = np.linspace(0, 5 * rc["tau"], 400)
ax[0, 0].plot(t * 1e3, first_order_response(t, 0, rc["V_s"], rc["tau"]), "k")
ax[0, 0].set(xlabel="time $t$ / ms", ylabel="$v_C$ / V")
t = np.linspace(0, 3 * mug["tau"], 400)
ax[0, 1].plot(t / 60, first_order_response(t, mug["T_0"], mug["T_inf"],
                                           mug["tau"]), "k")
ax[0, 1].axhline(mug["T_inf"], color="0.6", ls="--", lw=0.8)
ax[0, 1].set(xlabel="time $t$ / min", ylabel=r"$T$ / $^\circ$C")
x = np.linspace(0, gl["d"], 200)
ax[1, 0].plot(x * 1e3, first_order_response(x, gl["E_in"], 0, gl["delta"]), "k")
ax[1, 0].set(xlabel="depth $x$ / mm", ylabel="$E(x)$ / J", ylim=(0, None))
t = np.linspace(0, 5 * pc["tau_n"], 400)
ax[1, 1].plot(t * 1e6, first_order_response(t, 0, pc["dn_ss"], pc["tau_n"]) / 1e19, "k")
ax[1, 1].set(xlabel=r"time $t$ / $\mu$s", ylabel=r"$\Delta n$ / ($10^{19}$ m$^{-3}$)")
for a, lab, xr in zip(ax.flat, "abcd", (0.04, 0.96, 0.96, 0.04)):   # panel letters in the free corner;
    a.text(xr, 0.94, f"({lab})", transform=a.transAxes,              # the caption names the panels
           ha="left" if xr < 0.5 else "right", va="top")
fig.savefig(figure_path("ch01_four_responses.pdf"))

# ---- Figure 1.7: the same curve after scaling -----------------------------
fig, ax = plt.subplots(figsize=(3.35, 1.75), constrained_layout=True)  # printed at 0.62 linewidth
s = np.linspace(0, 5, 400)
ax.plot(s, np.exp(-s), "k", lw=1.2, label=r"$\hat y = \mathrm{e}^{-\hat s}$")
marks = [("electrical", rc["tau"], "o"), ("thermal", mug["tau"], "s"),
         ("optical", gl["delta"], "^"), ("semiconductor", pc["tau_n"], "D")]
s_pts = np.linspace(0.25, 4.75, 10)
for k, (name, scale, mk) in enumerate(marks):
    sp = s_pts + 0.06 * k                    # small offset so markers stay visible
    phys = sp * scale                        # back to seconds or metres
    y_hat = first_order_response(phys, 1.0, 0.0, scale)
    ax.plot(sp, y_hat, mk, ms=3.5, mfc="white", mec="k", mew=0.7, label=name)
ax.set(xlabel=r"scaled time or depth $\hat s = s/\tau$",
       ylabel=r"scaled distance $\hat y$", xlim=(0, 5), ylim=(0, 1.02))
ax.legend(frameon=False, ncol=1, fontsize=7)
fig.savefig(figure_path("ch01_one_curve.pdf"))
print("figures written")
