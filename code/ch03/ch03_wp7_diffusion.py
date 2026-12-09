"""Worked Problem 3.7 -- A boundary value problem: excess carriers between a junction and a back surface."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from scipy.integrate import solve_ivp
from bookio import check, put, figure_path

# BEGIN given
mu_n = 1400e-4         # electron mobility, undoped-silicon value, m^2/(V s) (Appendix data);
                       # within a few per cent of the value at N_A = 1e15 cm^-3
V_T = 0.025852         # thermal voltage at 300 K, V
N_A = 1.0e21           # acceptor doping of the p-type base, m^-3 (1e15 cm^-3)
n_i = 9.65e15          # intrinsic density of silicon at 300 K, m^-3 (Appendix data)
V_j = 0.50             # forward bias of the junction, V
S_metal = 1.0e4        # recombination velocity of a metal contact, m/s (1e6 cm/s, typical)
m_eff = 0.26           # conductivity effective mass of electrons in Si, units of m_e (Sze & Ng)
tau_n = 10e-6          # electron lifetime, s
W = 300e-6             # width of the p-type region, m
dn0 = 1.0              # excess density at the junction (normalised)
S_list = [0.0, 1.0, None, 100.0, np.inf]   # back-surface recombination velocities, m/s; None = D/L
N = 60                 # grid intervals for the direct (finite-difference) solution
# END given

# BEGIN solve
D = mu_n * V_T
L = np.sqrt(D * tau_n)
w = W / L
S_list[2] = D / L                                  # the special value S = D/L


def exact(x, S):
    """dn'' = dn/L^2, dn(0) = dn0, -D dn'(W) = S dn(W)."""
    u = (W - x) / L
    s = np.inf if np.isinf(S) else S * L / D
    if np.isinf(s):                                # ohmic contact: dn(W) = 0
        return dn0 * np.sinh(u) / np.sinh(w)
    return dn0 * (np.cosh(u) + s * np.sinh(u)) / (np.cosh(w) + s * np.sinh(w))


def flux_ratio(S, w=w):
    """Diffusion flux into the region, in units of the long-region flux D dn0 / L."""
    if np.isinf(S):
        return 1 / np.tanh(w)
    s = S * L / D
    return (np.sinh(w) + s * np.cosh(w)) / (np.cosh(w) + s * np.sinh(w))


def direct(S, N):
    """Grid solution: second difference inside, ghost node for the Robin end."""
    h = W / N
    A = np.zeros((N + 1, N + 1)); b = np.zeros(N + 1)
    A[0, 0] = 1.0; b[0] = dn0
    for i in range(1, N):
        A[i, i - 1:i + 2] = [1.0, -2.0 - (h / L)**2, 1.0]
    if np.isinf(S):
        A[N, N] = 1.0
    else:                                          # dn_{N+1} = dn_{N-1} - 2 h S/D dn_N
        A[N, N - 1:N + 1] = [2.0, -2.0 - (h / L)**2 - 2 * h * S / D]
    return np.linalg.solve(A, b)


def shoot(S):
    """Shooting: two initial-value runs from x = 0, combined to meet the end condition."""
    ends = []
    for slope in (0.0, 1.0 / L):
        s = solve_ivp(lambda x, y: [y[1], y[0] / L**2], (0, W), [dn0, slope],
                      rtol=1e-12, atol=1e-14)
        ends.append(s.y[:, -1])
    g = lambda e: (e[0] if np.isinf(S) else D * e[1] + S * e[0])
    a = g(ends[0]) / (g(ends[0]) - g(ends[1]))    # end condition is linear in the slope
    return (1 - a) * ends[0][0] + a * ends[1][0], a / L    # dn(W), slope dn'(0)


x = np.linspace(0, W, N + 1)
err_fd = {N_: np.max(np.abs(direct(10.0, N_) - exact(np.linspace(0, W, N_ + 1), 10.0)))
          for N_ in (N, 2 * N)}
p_fd = np.log2(err_fd[N] / err_fd[2 * N])
ratios = [flux_ratio(S) for S in S_list]
dnW = [exact(W, S) for S in S_list]
end_shoot, slope_shoot = shoot(10.0)
err_shoot = abs(end_shoot - exact(W, 10.0)) / exact(W, 10.0)
# how a relative rounding error eps in the starting slope grows at the far end
# (insulated end, S = 0): relative error in dn(W) = eps * sinh(w)^2
eps = np.finfo(float).eps
amp = {k: np.sinh(k)**2 for k in (5, 10, 15, 20)}
# the grid solution is not affected: a region 20 L long, insulated end
xs20 = np.linspace(0, 20 * L, 801)
W_save = W; W = 20 * L; w = 20.0
fd20 = direct(0.0, 800)
err20 = np.max(np.abs(fd20 - exact(xs20, 0.0)))
# shooting on the same long region does fail
ends20 = []
for slope in (0.0, 1.0 / L):
    s20 = solve_ivp(lambda x, y: [y[1], y[0] / L**2], (0, W), [dn0, slope], rtol=1e-12, atol=1e-14)
    ends20.append(s20.y[:, -1])
a20 = ends20[0][1] / (ends20[0][1] - ends20[1][1])
shoot20 = (1 - a20) * ends20[0][0] + a20 * ends20[1][0]
err_shoot20 = abs(shoot20 / exact(W, 0.0) - 1)
W = W_save; w = W / L


def shoot_err(k):
    """Relative error of the shooting end value, insulated end, region k L long."""
    Wk = k * L
    ends_k = []
    for slope in (0.0, 1.0 / L):
        sk = solve_ivp(lambda x, y: [y[1], y[0] / L**2], (0, Wk), [dn0, slope],
                       rtol=1e-12, atol=1e-14)
        ends_k.append(sk.y[:, -1])
    ak = ends_k[0][1] / (ends_k[0][1] - ends_k[1][1])
    end_k = (1 - ak) * ends_k[0][0] + ak * ends_k[1][0]
    return abs(end_k * np.cosh(k) / dn0 - 1)      # exact end value dn0 / cosh(k)


meas = {k: shoot_err(k) for k in (10, 15, 20)}
# injection by the forward-biased junction (law of the junction), low injection
n_p0 = n_i**2 / N_A
dn0_phys = n_p0 * np.expm1(V_j / V_T)
s_metal = S_metal * L / D                          # normalised metal-contact velocity
k_B, m_e = 1.380649e-23, 9.1093837139e-31          # exact SI value; CODATA 2022
S_kin = np.sqrt(8 * k_B * 300.0 / (np.pi * m_eff * m_e)) / 4   # one-way thermal flux bound, m/s
# END solve

put("ch03.bvp.D", D, unit=r"\square\centi\metre\per\second", scale=1e-4, digits=3)
put("ch03.bvp.taun", tau_n, unit=r"\micro\second", scale=1e-6, digits=2)
put("ch03.bvp.L", L, unit=r"\micro\metre", scale=1e-6, digits=3)
put("ch03.bvp.W", W, unit=r"\micro\metre", scale=1e-6, digits=3)
put("ch03.bvp.w", w, digits=3)
put("ch03.bvp.N", N, fixed=0)
put("ch03.bvp.Sspecial", S_list[2], unit=r"\centi\metre\per\second", scale=1e-2, digits=3)
for k, S in zip(("zero", "one", "special", "hundred", "ohmic"), S_list):
    put(f"ch03.bvp.ratio{k}", flux_ratio(S), digits=3)
    put(f"ch03.bvp.end{k}", exact(W, S), digits=3, atol=1e-15)
put("ch03.bvp.errfd", err_fd[N], digits=2, rtol=1e-6)
put("ch03.bvp.pfd", p_fd, fixed=2, rtol=1e-6)
put("ch03.bvp.errshoot", err_shoot, digits=1, bound=1e-12)
for k, v in amp.items():
    put(f"ch03.bvp.amp{k}", v, digits=2)
    put(f"ch03.bvp.shooterr{k}", eps * v, digits=2)
put("ch03.bvp.NA", N_A, unit=r"\per\cubic\centi\metre", scale=1e6, digits=2)
put("ch03.bvp.Vj", V_j, unit=r"\volt", digits=2)
put("ch03.bvp.np0", n_p0, unit=r"\per\cubic\centi\metre", scale=1e6, digits=3)
put("ch03.bvp.dn0", dn0_phys, unit=r"\per\cubic\centi\metre", scale=1e6, digits=2)
put("ch03.bvp.inj", dn0_phys / N_A, digits=2)
put("ch03.bvp.Smetal", S_metal, unit=r"\centi\metre\per\second", scale=1e-2, digits=1)
put("ch03.bvp.smetal", s_metal, digits=2)
put("ch03.bvp.Skin", S_kin, unit=r"\centi\metre\per\second", scale=1e-2, digits=1)
put("ch03.bvp.fluxchg", (flux_ratio(np.inf) / flux_ratio(0.0) - 1) * 100, unit=r"\percent", digits=2)
put("ch03.bvp.errtwenty", err20, digits=1, rtol=1e-3, atol=1e-12)

check(err_shoot20 > 1.0 and abs(p_fd - 2) < 0.05 and err_shoot < 1e-8 and abs(flux_ratio(D / L) - 1) < 1e-14,

      "ch03_wp7_diffusion: err_shoot20 > 1.0 and abs(p_fd - 2) < 0.05 and err_shoot < 1e-8 and abs(flux_ratio(D / L) - 1) < 1e-14")
check(err20 < 1e-3 and dn0_phys / N_A < 0.1 and meas[10] < 1e-6 and meas[20] > 1e-2,
      "ch03_wp7_diffusion: err20 < 1e-3 and dn0_phys / N_A < 0.1 and meas[10] < 1e-6 and meas[20] > 1e-2")
# the measured shooting errors are rounding noise (their last digits depend on the
# processor), so they are checked, not printed: within a factor 30 of eps sinh^2(k)
check(all(abs(np.log10(meas[k] / (eps * amp[k]))) < 1.5 for k in (10, 15)),
      "ch03_wp7_diffusion: all(abs(np.log10(meas[k] / (eps * amp[k]))) < 1.5 for k in (10, 15))")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.2))
xf = np.linspace(0, W, 300)
labels = (r"$S$ = 0 (passivated)", r"$S$ = 1 m/s", r"$S = D_n/L_n$", r"$S$ = 100 m/s", "ohmic contact")
for S, lab, st in zip(S_list, labels, ("-", "--", "-.", ":", "-")):
    ax[0].plot(xf * 1e6, exact(xf, S), "k", ls=st, lw=1.3 if st != "-" or S == 0 else 0.8,
               label=lab)
ax[0].plot(x * 1e6, direct(10.0, N), "o", ms=2.2, mfc="white", mec="0.4", mew=0.5,
           label=r"grid, $S$ = 10 m/s")
ax[0].set_xlabel(r"$x$ / $\mu$m"); ax[0].set_ylabel(r"$\Delta n / \Delta n_0$")
ax[0].set_title("(a) one equation, five back surfaces", fontsize=8)
ax[0].set_ylim(-0.95, 1.05); ax[0].legend(frameon=False, fontsize=7, loc="lower left", ncol=2, columnspacing=0.8, handlelength=1.8)
ss = np.logspace(-2, 2, 300)
for ww, st in ((0.5, ":"), (w, "-"), (3.0, "--")):
    s_ = ss
    r = (np.sinh(ww) + s_ * np.cosh(ww)) / (np.cosh(ww) + s_ * np.sinh(ww))
    ax[1].loglog(ss, r, "k", ls=st, lw=1.1, label=rf"$W/L_n$ = {ww:.2g}")
ax[1].axvline(1, color="0.7", lw=0.6)
ax[1].set_yticks([0.5, 1, 2]); ax[1].set_yticklabels(["0.5", "1", "2"])
ax[1].minorticks_off()
ax[1].set_xlabel(r"$\hat{S} = S L_n/D_n$"); ax[1].set_ylabel("flux / long-region flux")
ax[1].set_title("(b) collected flux", fontsize=8)
ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(figure_path("ch03_bvp.pdf"))
