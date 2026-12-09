"""Section 3.3 -- Families of responses: input, initial value and system varied."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from scipy.integrate import solve_ivp
from bookio import check, put, figure_path

# BEGIN given
# time in units of tau, input in units of its size, K = 1 unless stated
y0s = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0]     # initial values of the step family
widths = [2.0, 1.0, 0.5, 0.1]              # pulse widths at unit area
wts = [0.1, 1.0, 10.0]                     # omega tau of the sine family
taus = [0.5, 1.0, 2.0]                     # time constants of the system family
t_back = 5.0                               # length of a backward (final-value) run
# END given

# BEGIN solve
step = lambda t, y0=0.0: 1 + (y0 - 1) * np.exp(-t)
# (a) impulse, step and ramp: each is the integral of the one before
t = np.linspace(0, 6, 6001)
imp, stp, rmp = np.exp(-t), 1 - np.exp(-t), t - 1 + np.exp(-t)
d_step = np.max(np.abs(np.gradient(stp, t)[5:-5] - imp[5:-5]))
d_ramp = np.max(np.abs(np.gradient(rmp, t)[5:-5] - stp[5:-5]))
area_imp = np.trapezoid(np.exp(-np.linspace(0, 40, 40001)), np.linspace(0, 40, 40001))
# (b) initial values: solver run against zero-input plus zero-state response
f = lambda t, y: 1.0 - y
s = solve_ivp(f, (0, 6), [2.0], t_eval=t, rtol=1e-11, atol=1e-12)
superpos = np.max(np.abs(s.y[0] - (2.0 * np.exp(-t) + (1 - np.exp(-t)))))
memory5 = np.exp(-5.0)                     # fraction of the initial offset left at 5 tau
# (c) pulses of unit area: peak and its time against the impulse response
peaks = {w: (1 - np.exp(-w)) / w for w in widths}
# (d) sine family: steady gain and phase lag
gain = {w: 1 / np.sqrt(1 + w**2) for w in wts}
phase = {w: np.degrees(np.arctan(w)) for w in wts}
# (f) final-value problem: an error delta in y(T) becomes delta e^{T/tau} in y(0)
amp_back = np.exp(t_back)
# END solve

for w in widths:
    put(f"ch03.fam.peak{format(w, 'g').replace('.', '')}", peaks[w], digits=3)
for w in wts:
    k = format(w, "g").replace(".", "")
    put(f"ch03.fam.gain{k}", gain[w], digits=3)
    put(f"ch03.fam.phase{k}", phase[w], unit=r"\degree", digits=3)
put("ch03.fam.dstep", d_step, digits=1, order=True)
put("ch03.fam.superpos", superpos, digits=1, bound=1e-10)
put("ch03.fam.areaimp", area_imp, digits=6, rtol=1e-8)
put("ch03.fam.memory", memory5 * 100, unit=r"\percent", digits=2)
put("ch03.fam.back", amp_back, digits=3)
check(d_step < 1e-4 and d_ramp < 1e-4 and superpos < 1e-9,
      "ch03_families: d_step < 1e-4 and d_ramp < 1e-4 and superpos < 1e-9")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(3, 2, figsize=(5.6, 5.6))
a = ax[0, 0]
a.plot(t, imp, "k:", lw=1.2, label=r"impulse: $\mathrm{e}^{-t/\tau}$")
a.plot(t, stp, "k-", lw=1.2, label=r"step: $1-\mathrm{e}^{-t/\tau}$")
a.plot(t, rmp, "k--", lw=1.2, label=r"ramp: $t/\tau-1+\mathrm{e}^{-t/\tau}$")
a.set_ylim(0, 4.6); a.legend(frameon=False, fontsize=7, loc="upper left")
a.set_title("(a) impulse, step, ramp", fontsize=8)
a = ax[0, 1]
for y0 in y0s:
    a.plot(t, step(t, y0), "k", lw=0.9)
    a.text(-0.15, y0, f"{y0:g}", fontsize=7, ha="right", va="center")
a.plot(t, 2 * np.exp(-t), color="0.55", ls="--", lw=0.9, label="zero-input part")
a.plot(t, 1 - np.exp(-t), color="0.55", ls=":", lw=0.9, label="zero-state part")
a.set_xlim(-0.6, 6); a.legend(frameon=False, fontsize=7, loc="lower right")
a.set_title(r"(b) step from different $y_0$", fontsize=8)
a = ax[1, 0]
for w, st in zip(widths, ("-", "--", "-.", ":")):
    y = np.where(t < w, (1 - np.exp(-t)) / w, (1 - np.exp(-w)) / w * np.exp(-(t - w)))
    a.plot(t, y, "k", ls=st, lw=1.0, label=rf"width {w:g}$\tau$")
a.plot(t, imp, color="0.6", lw=2.2, alpha=0.5, label="impulse response")
a.set_xlim(0, 5); a.set_ylim(0, 1.75); a.legend(frameon=False, fontsize=7, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.8)
a.set_title("(c) pulses of unit area", fontsize=8)
a = ax[1, 1]
for tau, st in zip(taus, (":", "-", "--")):
    a.plot(t, 1 - np.exp(-t / tau), "k", ls=st, lw=1.0, label=rf"$\tau$ = {tau:g}")
a.legend(frameon=False, fontsize=7, loc="lower right")
a.set_title(r"(d) step, three time constants", fontsize=8)
a.set_xlabel(r"$t$ (units of the middle $\tau$)")
a = ax[2, 0]
for r, y0, st in ((0.5, 0, ":"), (1, 0, "-"), (1, 2, "--")):
    a.plot(t, r * (t - 1) + (y0 + r) * np.exp(-t), "k", ls=st, lw=1.0,
           label=rf"rate {r:g}, $y_0$ = {y0:g}")
a.plot(t, t, color="0.6", lw=0.8, label="input, rate 1")
a.legend(frameon=False, fontsize=7, loc="upper left")
a.set_title("(e) ramps: rate and start varied", fontsize=8)
a = ax[2, 1]
w = np.logspace(-2, 2, 400)
a.loglog(w, 1 / np.sqrt(1 + w**2), "k", lw=1.2, label="gain")
b = a.twinx()
b.semilogx(w, np.degrees(np.arctan(w)), "k--", lw=1.0)
b.set_ylabel(r"phase lag / $^\circ$", fontsize=7); b.set_ylim(0, 90)
a.axvline(1, color="0.7", lw=0.6)
a.set_xlabel(r"$\omega\tau$"); a.set_ylabel("gain")
a.set_title("(f) sines: gain (solid), lag (dashed)", fontsize=8)
for a in (ax[0, 0], ax[0, 1], ax[1, 0], ax[2, 0]):
    a.set_xlabel(r"$t/\tau$")
fig.tight_layout()
fig.savefig(figure_path("ch03_families.pdf"))
