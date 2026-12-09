"""Worked Problem 2.8 -- The heat equation in time: FTCS, backward Euler and Crank-Nicolson."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, figure_path, check

# BEGIN given
L = 20e-3                         # thickness of the glass plate, m
k, rho, c_p = 1.4, 2225.0, 835.0  # borosilicate glass at 300 K (Appendix B), held constant
T_i, T_s = 20.0, 80.0             # initial and face temperatures, degC
t_end = 120.0                     # s
N = 200                           # grid intervals across the plate
# END given

# BEGIN solve
D = k / (rho * c_p)
dx = L / N
x = np.linspace(0.0, L, N + 1)

def exact_centre(t, terms=200):
    m = np.arange(terms)
    a = (2 * m + 1) * np.pi
    s = np.sum(4 * (-1.0)**m / a * np.exp(-a**2 * D * t / L**2))
    return T_s + (T_i - T_s) * s

def ftcs(r, n_steps):
    """Explicit forward-time, centred-space scheme; returns the final field."""
    T = np.full(N + 1, T_i); T[0] = T[-1] = T_s
    for _ in range(n_steps):
        T[1:-1] = T[1:-1] + r * (T[2:] - 2 * T[1:-1] + T[:-2])
    return T

def theta_scheme(theta, dt, n_steps):
    """theta = 1: backward Euler (BTCS); theta = 1/2: Crank-Nicolson."""
    r = D * dt / dx**2
    n = N - 1                                      # interior unknowns
    a = np.full(n, -theta * r); b = np.full(n, 1 + 2 * theta * r); c = a.copy()
    T = np.full(N + 1, T_i); T[0] = T[-1] = T_s
    for _ in range(n_steps):
        rhs = T[1:-1] + (1 - theta) * r * (T[2:] - 2 * T[1:-1] + T[:-2])
        rhs[0] += theta * r * T_s; rhs[-1] += theta * r * T_s
        # Thomas algorithm for the tridiagonal system
        cp = np.zeros(n); dp = np.zeros(n)
        cp[0] = c[0] / b[0]; dp[0] = rhs[0] / b[0]
        for i in range(1, n):
            den = b[i] - a[i] * cp[i - 1]
            cp[i] = c[i] / den
            dp[i] = (rhs[i] - a[i] * dp[i - 1]) / den
        u = np.zeros(n); u[-1] = dp[-1]
        for i in range(n - 2, -1, -1):
            u[i] = dp[i] - cp[i] * u[i + 1]
        T[1:-1] = u
    return T

ic = N // 2
Tc_exact = exact_centre(t_end)
r_ok = 0.4
dt_ok = r_ok * dx**2 / D
n_ok = int(round(t_end / dt_ok))
dt_ok = t_end / n_ok
err_ftcs = abs(ftcs(D * dt_ok / dx**2, n_ok)[ic] - Tc_exact)
T_bad = ftcs(0.6, 100)                             # r = 0.6: unstable
blow = np.max(np.abs(T_bad - T_s))
# time error alone: against the same grid stepped with a tiny Crank-Nicolson step
T_ref = theta_scheme(0.5, 1 / 16, int(round(t_end * 16)))[ic]
err_grid = abs(T_ref - Tc_exact)                   # what the grid itself costs
dts = [8.0, 4.0, 2.0, 1.0]
err_be = [abs(theta_scheme(1.0, dt, int(round(t_end / dt)))[ic] - T_ref) for dt in dts]
err_cn = [abs(theta_scheme(0.5, dt, int(round(t_end / dt)))[ic] - T_ref) for dt in dts]
p_be = np.log2(err_be[-2] / err_be[-1])
p_cn = np.log2(err_cn[-2] / err_cn[-1])
r_big = D * 30.0 / dx**2                           # a very long step
T_cn30 = theta_scheme(0.5, 30.0, 4)
T_be30 = theta_scheme(1.0, 30.0, 4)
m_ = np.arange(200)
a_ = (2 * m_ + 1) * np.pi
T_face_exact = T_s + (T_i - T_s) * np.sum(4 * (-1.0)**m_ / a_ * np.cos(a_ * (dx - L / 2) / L)
                                          * np.exp(-a_**2 * D * t_end / L**2))
# END solve

# BEGIN sensitivity
# sensitivity of the centre temperature to the properties (central differences)
def centre_with(kk, cc, t=t_end, terms=200):
    DD = kk / (rho * cc)
    m = np.arange(terms); a = (2 * m + 1) * np.pi
    return T_s + (T_i - T_s) * np.sum(4 * (-1.0)**m / a * np.exp(-a**2 * DD * t / L**2))
dk, dc = 1e-3 * k, 1e-3 * c_p
c_k = (centre_with(k + dk, c_p) - centre_with(k - dk, c_p)) / (2 * dk)    # K per W/(m K)
c_c = (centre_with(k, c_p + dc) - centre_with(k, c_p - dc)) / (2 * dc)    # K per J/(kg K)
a_k, a_c = 0.10 * k, 0.05 * c_p           # bounds: +-10 % on k, +-5 % on c_p
u_Tc = np.sqrt((c_k * a_k / np.sqrt(3))**2 + (c_c * a_c / np.sqrt(3))**2)
# the copper blocks are not ideal: effusivities and a finite block
k_cu, rho_cu, c_cu = 401.0, 8933.0, 385.0            # pure copper, 300 K (Appendix B)
e_g, e_cu = np.sqrt(k * rho * c_p), np.sqrt(k_cu * rho_cu * c_cu)
T_contact = (e_cu * T_s + e_g * T_i) / (e_cu + e_g)  # two semi-infinite bodies
L_cu = 30e-3                                         # block thickness, back face at T_s
def half_plate(with_block, n_g=100, n_cu=60, dt=0.01):
    """Backward Euler finite volumes on the half plate (symmetry at the centre)."""
    dxg = L / 2 / n_g
    kk = [k] * n_g; dd = [dxg] * n_g; cc = [rho * c_p * dxg] * n_g; T0 = [T_i] * n_g
    if with_block:
        dxc = L_cu / n_cu
        kk += [k_cu] * n_cu; dd += [dxc] * n_cu; cc += [rho_cu * c_cu * dxc] * n_cu
        T0 += [T_s] * n_cu
    kk, dd, cc = np.array(kk), np.array(dd), np.array(cc)
    n = kk.size
    g = 1 / (dd[:-1] / (2 * kk[:-1]) + dd[1:] / (2 * kk[1:]))  # between cells
    g_end = 2 * kk[-1] / dd[-1]                                # last cell to T_s
    A = np.zeros((n, n))
    A[np.arange(n - 1), np.arange(1, n)] = g; A[np.arange(1, n), np.arange(n - 1)] = g
    A[np.arange(n), np.arange(n)] = -np.r_[g, 0] - np.r_[0, g]
    A[-1, -1] -= g_end
    b = np.zeros(n); b[-1] = g_end * T_s
    M = np.diag(cc / dt) - A
    Minv = np.linalg.inv(M)
    T = np.array(T0, dtype=float)
    for _ in range(int(round(t_end / dt))):
        T = Minv @ (cc / dt * T + b)
    return T[0]
dTc_block = half_plate(True) - half_plate(False)
# FTCS with a convective end: positivity bound against the eigenvalue limit
N_r, Bi_d = 50, 1.0
Mf = np.zeros((N_r, N_r))                 # unknowns T_1..T_N (T_0 fixed), times Fo
for i in range(N_r - 1):
    Mf[i, i] = -2.0
    if i > 0: Mf[i, i - 1] = 1.0
    Mf[i, i + 1] = 1.0
Mf[-1, -2] = 2.0; Mf[-1, -1] = -2.0 - 2.0 * Bi_d   # ghost node at the Robin end
Fo_eig = 2.0 / np.max(np.abs(np.linalg.eigvals(Mf)))
Fo_pos = 1.0 / (2.0 * (1.0 + Bi_d))
# END sensitivity

put("ch02.heat.L", L, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch02.heat.D", D, unit=r"\square\milli\metre\per\second", scale=1e-6, digits=3)
put("ch02.heat.Ti", T_i, unit=r"\degreeCelsius", digits=2)
put("ch02.heat.Ts", T_s, unit=r"\degreeCelsius", digits=2)
put("ch02.heat.tend", t_end, unit=r"\second", digits=3)
put("ch02.heat.N", N, fixed=0)
put("ch02.heat.dx", dx, unit=r"\micro\metre", scale=1e-6, digits=3)
put("ch02.heat.Tc", Tc_exact, unit=r"\degreeCelsius", digits=3)
put("ch02.heat.Tcfine", Tc_exact, unit=r"\degreeCelsius", fixed=3)
put("ch02.heat.dtok", dt_ok, unit=r"\milli\second", scale=1e-3, digits=3)
put("ch02.heat.nok", n_ok, fixed=0)
put("ch02.heat.errftcs", err_ftcs, unit=r"\kelvin", digits=2, rtol=1e-5)
put("ch02.heat.blow", blow, unit=r"\kelvin", digits=2, rtol=1e-6)
for dt, eb, ec in zip(dts, err_be, err_cn):
    put(f"ch02.heat.be{int(dt)}", eb, unit=r"\kelvin", digits=2, rtol=1e-6)
    put(f"ch02.heat.cn{int(dt)}", ec, unit=r"\kelvin", digits=2, rtol=1e-5)
put("ch02.heat.pbe", p_be, fixed=2, rtol=1e-5)
put("ch02.heat.pcn", p_cn, fixed=2, rtol=1e-5)
tau_1 = L**2 / (np.pi**2 * D)                    # time constant of the first mode, s
put("ch02.heat.tauone", tau_1, unit=r"\second", digits=2)
put("ch02.heat.zigzag", abs(1 - 4 * 0.6), digits=2, rtol=1e-12)   # |1 - 4r| at r = 0.6
put("ch02.heat.rok", r_ok, digits=1)
put("ch02.heat.rbad", 0.6, digits=1)
# a hot-water bath is not a Dirichlet face: Biot number h (L/2) / k for water
h_lo, h_hi = 300.0, 3000.0                     # W/(m^2 K), still to agitated water
put("ch02.heat.hlo", h_lo, unit=r"\watt\per\square\metre\per\kelvin", digits=1)
put("ch02.heat.hhi", h_hi, unit=r"\watt\per\square\metre\per\kelvin", digits=1)
put("ch02.heat.Bilo", h_lo * L / 2 / k, digits=2)
put("ch02.heat.Bihi", h_hi * L / 2 / k, digits=2)
put("ch02.heat.dtbig", 30.0, unit=r"\second", digits=2)
put("ch02.heat.rbig", r_big, digits=3)
put("ch02.heat.errgrid", err_grid, unit=r"\kelvin", digits=2, rtol=1e-5)
put("ch02.heat.faceexact", T_face_exact, unit=r"\degreeCelsius", digits=3)
put("ch02.heat.facecn", T_cn30[1], unit=r"\degreeCelsius", digits=3, rtol=1e-8)
put("ch02.heat.facebe", T_be30[1], unit=r"\degreeCelsius", digits=3, rtol=1e-8)
put("ch02.heat.becentre30", T_be30[ic], unit=r"\degreeCelsius", digits=4, rtol=1e-8)
put("ch02.heat.cncentre30", T_cn30[ic], unit=r"\degreeCelsius", digits=4, rtol=1e-8)
put("ch02.heat.ck", c_k, unit=r"\metre\kelvin\squared\per\watt", digits=3, rtol=1e-6)
put("ch02.heat.dTk", c_k * a_k, unit=r"\kelvin", digits=2, rtol=1e-6)
put("ch02.heat.dTc", c_c * a_c, unit=r"\kelvin", digits=2, rtol=1e-6)
put("ch02.heat.uTc", u_Tc, unit=r"\kelvin", digits=2, rtol=1e-6)
put("ch02.heat.effratio", e_cu / e_g, digits=2)
put("ch02.heat.Tcontact", T_contact, unit=r"\degreeCelsius", digits=3)
put("ch02.heat.Lcu", L_cu, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch02.heat.dTblock", dTc_block, unit=r"\kelvin", digits=2, rtol=1e-6)
put("ch02.heat.foeig", Fo_eig, fixed=2, rtol=1e-9)
put("ch02.heat.fopos", Fo_pos, fixed=2)
check(Fo_eig > Fo_pos and dTc_block < 0, "ch02_wp8_heat.py: Fo_eig > Fo_pos and dTc_block < 0")
check(blow > 1e3 and abs(p_be - 1) < 0.15 and abs(p_cn - 2) < 0.15, "ch02_wp8_heat.py: blow > 1e3 and abs(p_be - 1) < 0.15 and abs(p_cn - 2) < 0.15")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.6))
def exact_field(t, terms=200):
    m = np.arange(terms)[:, None]
    a = (2 * m + 1) * np.pi
    s = np.sum(4 * (-1.0)**m / a * np.cos(a * (x - L / 2) / L) * np.exp(-a**2 * D * t / L**2), axis=0)
    return T_s + (T_i - T_s) * s
for t, st in ((15.0, ":"), (60.0, "--"), (120.0, "-")):
    ax[0].plot(x * 1e3, exact_field(t), "k", ls=st, lw=1.0, label=f"exact, {t:.0f} s")
    Tn = theta_scheme(0.5, 4.0, int(round(t / 4.0)))
    ax[0].plot(x[::10] * 1e3, Tn[::10], "o", ms=2.5, mfc="white", mec="k", mew=0.6)
ax[0].plot(x * 1e3, T_cn30, color="0.55", lw=0.9, label="CN, $\\Delta t$ = 30 s")
ax[0].set_xlabel("$x$ / mm"); ax[0].set_ylabel(r"$T$ / $^\circ$C")
ax[0].set_title("(a) profiles; circles: CN, $\\Delta t$ = 4 s", fontsize=8)
h0, l0 = ax[0].get_legend_handles_labels()
ax[1].loglog(dts, err_be, "s-", color="0.4", mfc="white", ms=3.5, lw=0.9, label="backward Euler")
ax[1].loglog(dts, err_cn, "D-", color="k", mfc="white", ms=3.5, lw=0.9, label="Crank\u2013Nicolson")
ax[1].set_xticks(dts); ax[1].set_xticklabels([f"{d:g}" for d in dts])
ax[1].minorticks_off()
ax[1].set_xlabel(r"$\Delta t$ / s"); ax[1].set_ylabel("centre error / K")
ax[1].set_title("(b) error at 120 s", fontsize=8)
ax[1].legend(frameon=False, fontsize=6)
fig.legend(h0, l0, loc="lower center", ncol=4, fontsize=6, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(figure_path("ch02_heat_schemes.pdf"))
