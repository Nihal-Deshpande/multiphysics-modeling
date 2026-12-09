"""Section 3.2 -- Test signals, the Dirac delta and the impulse as a jump."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from scipy.integrate import solve_ivp
from bookio import check, put, figure_path

# BEGIN given
eps_fig = [1.0, 0.5, 0.2, 0.1]          # pulse widths drawn, units of tau
eps_num = [0.1, 0.01]                   # pulse widths reported
a_sift = 1.0                            # sifting point for f(t) = cos t
# physical impulses: charge, optical energy and heat delivered in a short burst
C_rc, Q_rc = 10e-9, 10e-9               # filter capacitor of WP 3.1 (F), charge packet (C)
R_lam, C_pd, E_opt = 0.5, 10e-12, 1e-12 # photodiode of WP 3.2: A/W, F, pulse energy J
d_b, rho_b, c_b, E_heat = 10e-3, 7832.0, 434.0, 10.0  # steel ball of WP 3.4, heat pulse J
k_b = 63.9                                 # its conductivity at 300 K, W/(m K)
# END given

# BEGIN solve
H = lambda t: np.where(t >= 0, 1.0, 0.0)                     # Heaviside step
rect = lambda t, e: (H(t) - H(t - e)) / e                     # unit-area pulse, width e
gauss = lambda t, e: np.exp(-0.5 * (t / e) ** 2) / (e * np.sqrt(2 * np.pi))

# (1) response of tau y' + y = rect_e(t) (K = tau = 1) after the pulse, against
#     the impulse response e^{-t}: exactly y = e^{-t} (e^e - 1)/e for t >= e
rel = {e: np.expm1(e) / e - 1 for e in eps_num}
# check the closed form: integrate y' = rect_e - y numerically in two pieces
# (during and after the pulse) and compare y(6) e^{6} - 1 with rel[e]
for e in eps_num:
    o = dict(rtol=1e-12, atol=1e-14)
    p1 = solve_ivp(lambda t, y: 1 / e - y, (0, e), [0.0], **o)
    p2 = solve_ivp(lambda t, y: -y, (e, 6.0), [p1.y[0, -1]], **o)
    check(abs(p2.y[0, -1] * np.exp(6.0) - 1 - rel[e]) < 1e-9,
          "ch03_signals: abs(p2.y[0, -1] * np.exp(6.0) - 1 - rel[e]) < 1e-9")

# (2) sifting with a Gaussian of width e: int cos(t) g_e(t - a) dt -> cos(a)
sift = {}
for e in eps_num:
    t = np.linspace(a_sift - 12 * e, a_sift + 12 * e, 200001)
    sift[e] = np.trapezoid(np.cos(t) * gauss(t - a_sift, e), t) - np.cos(a_sift)
    check(abs(sift[e] - np.cos(a_sift) * np.expm1(-e**2 / 2)) < 1e-10,
          "ch03_signals: abs(sift[e] - np.cos(a_sift) * np.expm1(-e**2 / 2)) < 1e-10")

# (3) running integral of a narrow pulse tends to the step
t = np.linspace(-1, 3, 40001)
run = np.cumsum(rect(t, 0.01)) * (t[1] - t[0])
step_err = np.max(np.abs(run[t > 0.02] - 1))

# (4) jumps caused by physical impulses: y(0+) - y(0-) = K * area / tau
dV_rc = Q_rc / C_rc                       # K = R, tau = RC, area = Q
dV_pd = R_lam * E_opt / C_pd              # K = R_lam R_L, tau = R_L C, area = E
V_b = np.pi / 6 * d_b**3
dT_b = E_heat / (rho_b * c_b * V_b)       # K = 1/(hA), tau = rho c V/(hA), area = E
# END solve

for e in eps_num:
    k = format(e, "g").replace(".", "")
    put(f"ch03.sig.rel{k}", rel[e] * 100, unit=r"\percent", digits=3)
    put(f"ch03.sig.sift{k}", abs(sift[e]), digits=2, rtol=1e-6)
put("ch03.sig.steperr", step_err, digits=1, bound=1e-12)
put("ch03.sig.Qrc", Q_rc, unit=r"\nano\coulomb", scale=1e-9, digits=2)
put("ch03.sig.dVrc", dV_rc, unit=r"\volt", digits=2)
put("ch03.sig.Eopt", E_opt, unit=r"\pico\joule", scale=1e-12, digits=2)
put("ch03.sig.dVpd", dV_pd, unit=r"\milli\volt", scale=1e-3, digits=2)
put("ch03.sig.Eheat", E_heat, unit=r"\joule", digits=2)
put("ch03.sig.Cb", rho_b * c_b * V_b, unit=r"\joule\per\kelvin", digits=3)
put("ch03.sig.dTb", dT_b, unit=r"\kelvin", digits=3)
put("ch03.sig.teqb", (d_b / 2)**2 / (np.pi**2 * k_b / (rho_b * c_b)), unit=r"\second", digits=2)
check(step_err < 1e-3,
      "ch03_signals: step_err < 1e-3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})

# Figure 1: the standard test inputs
tt = np.linspace(-1, 6, 7001)
fig, ax = plt.subplots(3, 2, figsize=(5.6, 4.3), sharex=True)
panels = [
    (H(tt), r"(a) unit step $\mathrm{H}(t)$"),
    (H(tt - 2), r"(b) delayed step $\mathrm{H}(t-t_0)$, $t_0 = 2\tau$"),
    (tt * H(tt), r"(c) unit ramp $t\,\mathrm{H}(t)$"),
    (H(tt) - H(tt - 1.5), r"(d) pulse $\mathrm{H}(t)-\mathrm{H}(t-T_\mathrm{w})$, $T_\mathrm{w} = 1.5\tau$"),
    (np.exp(-tt / 2) * H(tt), r"(e) exponential $\mathrm{e}^{-t/\tau_u}\mathrm{H}(t)$, $\tau_u = 2\tau$"),
    (np.sin(2 * tt) * H(tt), r"(f) sine $\sin(\omega t)\,\mathrm{H}(t)$, $\omega\tau = 2$"),
]
for a, (u, title) in zip(ax.flat, panels):
    a.plot(tt, u, "k", lw=1.2)
    a.axhline(0, color="0.7", lw=0.5); a.axvline(0, color="0.7", lw=0.5)
    a.set_title(title, fontsize=8)
ax[1, 0].set_ylim(-0.3, 6.3)
for a in ax[2]:
    a.set_xlabel(r"$t/\tau$")
fig.tight_layout()
fig.savefig(figure_path("ch03_signals.pdf"))

# Figure 2: the Dirac delta as a limit
fig, ax = plt.subplots(2, 2, figsize=(5.6, 3.8))
styles = ("-", "--", "-.", ":")
tz = np.linspace(-2.5, 2.5, 50001)
a = ax[0, 0]
for e, st in zip(eps_fig, styles):
    a.plot(tz, rect(tz, e), "k", ls=st, lw=1.0, label=rf"$T_\mathrm{{w}}$ = {e:g}")
a.set_ylim(0, 11); a.set_xlim(-0.5, 1.5); a.legend(frameon=False, fontsize=7)
a.set_title(r"(a) $\delta_\mathrm{w}(t)$: rectangles of unit area", fontsize=8)
a = ax[0, 1]
for e, st in zip(eps_fig, styles):
    a.plot(tz, gauss(tz, e), "k", ls=st, lw=1.0, label=rf"$T_\mathrm{{w}}$ = {e:g}")
a.set_ylim(0, 4.3); a.set_xlim(-2.5, 2.5); a.legend(frameon=False, fontsize=7)
a.set_title(r"(b) Gaussians of unit area, s.d. $T_\mathrm{w}$", fontsize=8)
a = ax[1, 0]
for e, st in zip(eps_fig, styles):
    a.plot(tz, np.cumsum(rect(tz, e)) * (tz[1] - tz[0]), "k", ls=st, lw=1.0)
a.plot(tz, H(tz), color="0.6", lw=2.2, alpha=0.5, label=r"$\mathrm{H}(t)$")
a.set_xlim(-0.5, 1.5); a.legend(frameon=False, fontsize=7, loc="lower right")
a.set_title(r"(c) running integral $\int_{-\infty}^{t}\delta_\mathrm{w}\,\mathrm{d}s$", fontsize=8)
a.set_xlabel(r"$t/\tau$")
a = ax[1, 1]
tr = np.linspace(0, 4, 4001)
for e, st in zip(eps_fig, styles):
    y = np.where(tr < e, (1 - np.exp(-tr)) / e, (1 - np.exp(-e)) / e * np.exp(-(tr - e)))
    a.plot(tr, y, "k", ls=st, lw=1.0)
a.plot(tr, np.exp(-tr), color="0.6", lw=2.2, alpha=0.5, label=r"$y_\delta = \mathrm{e}^{-t/\tau}$")
a.legend(frameon=False, fontsize=7)
a.set_title(r"(d) responses to $\delta_\mathrm{w}$ ($K = \tau = 1$)", fontsize=8)
a.set_xlabel(r"$t/\tau$")
fig.tight_layout()
fig.savefig(figure_path("ch03_delta.pdf"))
