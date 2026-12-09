"""Section 3.3 -- Complementary function and particular integral, input by input.

tau y' + y = K u(t), here with K = U = tau = 1 (time in units of tau, input and
output in units of the input size). For every input the general solution is
y = y_p(t) + A e^{-t/tau}, and y(0) = y0 fixes A = y0 - y_p(0).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from scipy.integrate import solve_ivp
from bookio import check, put, figure_path

# BEGIN given
y0 = 0.5                                  # start of the reported member of each family
y0s = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]   # the family drawn
wt = 2.0                                  # omega tau of the sine
tau_u = 2.0                               # time constant of the exponential input
t_imp, U_imp = 1.0, 1.0                   # time and area of the impulse
etas = [0.01, 0.001]                      # detuning of tau_u from tau for the limit
tol = 1e-8                                # agreement asked of the solver runs
# END given

# BEGIN solve
# each case: input u, particular integral y_p, its derivative
cases = {
    "step": (lambda t: np.ones_like(t), lambda t: np.ones_like(t),
             lambda t: np.zeros_like(t)),
    "ramp": (lambda t: t, lambda t: t - 1.0, lambda t: np.ones_like(t)),
}
# sine: try y_p = c_s sin(wt) + c_c cos(wt); matching sin and cos terms gives
#   c_s - wt c_c = 1  and  wt c_s + c_c = 0
M = np.array([[1.0, -wt], [wt, 1.0]])
c_s, c_c = np.linalg.solve(M, [1.0, 0.0])
cases["sine"] = (lambda t: np.sin(wt * t),
                 lambda t: c_s * np.sin(wt * t) + c_c * np.cos(wt * t),
                 lambda t: wt * (c_s * np.cos(wt * t) - c_c * np.sin(wt * t)))
# exponential: try y_p = c e^{-t/tau_u}; then c (1 - tau/tau_u) = 1
c_e = tau_u / (tau_u - 1.0)
cases["exp"] = (lambda t: np.exp(-t / tau_u), lambda t: c_e * np.exp(-t / tau_u),
                lambda t: -c_e / tau_u * np.exp(-t / tau_u))
# resonant exponential, tau_u = tau: try y_p = c t e^{-t}; then c = 1
cases["res"] = (lambda t: np.exp(-t), lambda t: t * np.exp(-t),
                lambda t: (1 - t) * np.exp(-t))

t = np.linspace(0, 8, 801)
resid = max(np.max(np.abs(dyp(t) + yp(t) - u(t))) for u, yp, dyp in cases.values())
A = {k: y0 - yp(np.zeros(1))[0] for k, (u, yp, dyp) in cases.items()}

# every closed form against a library solver started at y0
err = {}
o = dict(rtol=1e-12, atol=1e-13, t_eval=t)
for k, (u, yp, dyp) in cases.items():
    s = solve_ivp(lambda t, y: u(t) - y, (0, 8), [y0], **o)
    err[k] = np.max(np.abs(s.y[0] - (yp(t) + A[k] * np.exp(-t))))
# impulse at t_imp: solve to t_imp, add the jump K U_imp / tau, continue
s1 = solve_ivp(lambda t, y: -y, (0, t_imp), [y0], rtol=1e-12, atol=1e-13)
s2 = solve_ivp(lambda t, y: -y, (t_imp, 8), [s1.y[0, -1] + U_imp],
               rtol=1e-12, atol=1e-13, t_eval=t[t >= t_imp])
exact_imp = y0 * np.exp(-t) + U_imp * np.exp(-(t - t_imp)) * (t >= t_imp)
err["imp"] = np.max(np.abs(s2.y[0] - exact_imp[t >= t_imp]))

# exponential input from rest: peak where y' = 0
t_pk = tau_u * np.log(tau_u) / (tau_u - 1.0)
y_pk = c_e * (np.exp(-t_pk / tau_u) - np.exp(-t_pk))
# the exponential response tends to the resonant one as tau_u -> tau
tl = np.linspace(0, 20, 20001)
lim = {}
for eta in etas:
    tu = 1.0 + eta
    y_e = tu / (tu - 1.0) * (np.exp(-tl / tu) - np.exp(-tl))
    lim[eta] = np.max(np.abs(y_e - tl * np.exp(-tl)))


def first_peak(W, peak_switch=False):
    """Largest |y| in the first period of the source, in steady amplitudes, from rest.

    Source sin(W s) switched at its zero (peak_switch False) or cos(W s)
    switched at its peak (True); s = t/tau."""
    ph = np.arctan(W)
    s = np.linspace(0, 2 * np.pi / W, 400001)
    if peak_switch:
        y = np.cos(W * s - ph) - np.cos(ph) * np.exp(-s)
    else:
        y = np.sin(W * s - ph) + np.sin(ph) * np.exp(-s)
    return np.max(np.abs(y))


zc_cf = wt / np.sqrt(1 + wt**2)          # CF/steady amplitude, switched at the zero
zc_pk = first_peak(wt)
zc_pk10 = first_peak(10.0)
pk_pk10 = first_peak(10.0, peak_switch=True)
# END solve

put("ch03.cfpi.y0", y0, digits=2)
put("ch03.cfpi.wt", wt, digits=1)
put("ch03.cfpi.cs", c_s, digits=2)
put("ch03.cfpi.cc", c_c, digits=2)
put("ch03.cfpi.Astep", A["step"], digits=2)
put("ch03.cfpi.Aramp", A["ramp"], digits=2)
put("ch03.cfpi.Asine", A["sine"], digits=2)
put("ch03.cfpi.gain", np.hypot(c_s, c_c), digits=3)
put("ch03.cfpi.lag", np.degrees(np.arctan2(-c_c, c_s)), unit=r"\degree", digits=3)
put("ch03.cfpi.tauu", tau_u, digits=1)
put("ch03.cfpi.ce", c_e, digits=2)
put("ch03.cfpi.Aexp", A["exp"], digits=2)
put("ch03.cfpi.tpk", t_pk, digits=4)
put("ch03.cfpi.ypk", y_pk, digits=3)
put("ch03.cfpi.ypkres", np.exp(-1.0), digits=3)
put("ch03.cfpi.lim2", lim[0.01], digits=2, rtol=1e-6)
put("ch03.cfpi.lim3", lim[0.001], digits=2, rtol=1e-5)
put("ch03.cfpi.tol", tol, digits=1)
put("ch03.cfpi.zccf", zc_cf, digits=3)
put("ch03.cfpi.zcpk", zc_pk, digits=3)
put("ch03.cfpi.zcpkten", zc_pk10, digits=3)
put("ch03.cfpi.pkpkten", pk_pk10, digits=3)
check(resid < 1e-12 and max(err.values()) < tol,
      "ch03_cfpi: resid < 1e-12 and max(err.values()) < tol")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
tf = np.linspace(0, 6, 1201)
fig, ax = plt.subplots(3, 2, figsize=(5.6, 5.8))
titles = {"step": r"(a) step: $y_\mathrm{p} = KU$",
          "ramp": r"(b) ramp: $y_\mathrm{p} = K\dot{U}(t-\tau)$",
          "sine": r"(c) sine, $\omega\tau = 2$: $y_\mathrm{p} = 0.2\sin\omega t - 0.4\cos\omega t$",
          "exp": r"(d) exponential, $\tau_u = 2\tau$: $y_\mathrm{p} = 2KU\mathrm{e}^{-t/\tau_u}$",
          "res": r"(e) $\tau_u = \tau$: $y_\mathrm{p} = (KU/\tau)\,t\,\mathrm{e}^{-t/\tau}$"}
ylims = {"step": (-1.2, 2.2), "ramp": (-1.6, 5.5), "sine": (-1.2, 2.2),
         "exp": (-1.2, 2.2), "res": (-1.2, 2.2)}


def slope_field(a, f, ylim):
    """Short grey dashes with the slope dy/dt = f(t, y)."""
    T, Y = np.meshgrid(np.linspace(0.25, 5.75, 12), np.linspace(*ylim, 11)[1:-1])
    S = f(T, Y)
    L = np.hypot(1.0, S)
    a.quiver(T, Y, 1 / L, S / L, angles="xy", color="0.75", headwidth=0,
             headlength=0, headaxislength=0, pivot="middle", scale=28, width=0.004)


for a, k in zip(ax.flat, ["step", "ramp", "sine", "exp", "res"]):
    u, yp, dyp = cases[k]
    slope_field(a, lambda T, Y: u(T) - Y, ylims[k])
    for yy in y0s:
        a.plot(tf, yp(tf) + (yy - yp(np.zeros(1))[0]) * np.exp(-tf), "k", lw=0.8)
    a.plot(tf, yp(tf), color="0.45", ls="--", lw=1.8, label=r"$y_\mathrm{p}$ (no CF)")
    a.plot(tf, u(tf), color="0.45", ls=":", lw=1.0, label=r"input $u$")
    a.set_ylim(*ylims[k]); a.set_xlim(0, 6)
    a.set_title(titles[k], fontsize=7.5)
    a.legend(frameon=False, fontsize=7, loc={"ramp": "upper left", "sine": "upper right"}.get(k, "lower right"))
    if k == "step":                       # rise time of the member that starts at rest
        t10, t90 = np.log(1 / 0.9), np.log(1 / 0.1)
        for lev, tt in ((0.1, t10), (0.9, t90)):
            a.plot([tt, tt], [-1.2, lev], ":", color="0.3", lw=0.7)
        a.annotate("", xy=(t90, -0.85), xytext=(t10, -0.85),
                   arrowprops=dict(arrowstyle="<->", lw=0.7))
        a.text(t90 + 0.12, -0.95, r"$t_\mathrm{r} = \tau\ln 9$ (from rest)", fontsize=7)
a = ax[2, 1]
slope_field(a, lambda T, Y: -Y, (-1.2, 3.2))
for yy in y0s:
    y = yy * np.exp(-tf) + U_imp * np.exp(-(tf - t_imp)) * (tf >= t_imp)
    a.plot(np.where(np.abs(tf - t_imp) < 1e-9, np.nan, tf), y, "k", lw=0.8)
    a.plot([t_imp, t_imp], [yy * np.exp(-t_imp), yy * np.exp(-t_imp) + U_imp],
           color="0.45", lw=0.6, ls=":")
a.axvline(t_imp, color="0.7", lw=0.5)
a.set_ylim(-1.2, 3.2); a.set_xlim(0, 6)
a.set_title(r"(f) impulse at $t = \tau$: $y_\mathrm{p} = 0$, $A$ jumps by $KU_\delta/\tau$",
            fontsize=7.5)
for a in ax[2]:
    a.set_xlabel(r"$t/\tau$")
fig.tight_layout()
fig.savefig(figure_path("ch03_cfpi.pdf"))
