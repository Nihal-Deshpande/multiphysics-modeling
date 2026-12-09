"""Worked Problem 2.4 -- Four fields on 2D grids: heatmaps, contours and checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, figure_path, check

# BEGIN given
eps_0 = 8.8541878188e-12   # vacuum permittivity, F/m (CODATA 2022)
k_B = 1.380649e-23         # Boltzmann constant (exact), J/K
e = 1.602176634e-19        # elementary charge (exact), C
h_P = 6.62607015e-34       # Planck constant (exact), J s
c_0 = 299792458.0          # speed of light in vacuum (exact), m/s
# (a) electrical: two parallel line charges +rho_l at x = -d, -rho_l at x = +d
rho_l = 1e-9               # line charge density, C/m
d = 10e-3                  # half the spacing, m
L_box = 30e-3              # grid covers -L_box..L_box in x and y, m
y_p = 15e-3                # probe point (0, y_p), m
# (b) thermal: square plate, top edge hot, other three edges at T_c
W = 0.1                    # side, m
T_h = 100.0                # top edge, degC
T_c = 20.0                 # other edges, degC
# (c) optical: Gaussian beam in air
lam_0 = 1e-6               # wavelength, m
w_0 = 20e-6                # waist radius, m
P = 1e-3                   # beam power, W
n_beam = 401               # radial points for the power integral
# (d) semiconductor: thin p-type silicon wafer, light absorbed in a small spot
N_A = 1e21                 # acceptor density, 1/m^3 (1e15 cm^-3)
mu_n = 0.14                # electron mobility, m^2/(V s) (Appendix B)
T_K = 300.0                # temperature, K
tau_n = 100e-6             # electron (minority-carrier) lifetime, s
d_w = 50e-6                # wafer thickness, m
P_abs = 10e-6              # optical power absorbed in the spot, W
lam_s = 1064e-9            # wavelength of the light, m
# END given

# BEGIN grid
def grid2d(x_min, x_max, y_min, y_max, nx, ny):
    """Nodes of a 2D grid; X[j, i] = x_i, Y[j, i] = y_j (rows are y)."""
    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    X, Y = np.meshgrid(x, y)
    return x, y, X, Y
# END grid

# BEGIN electric
def potential(X, Y):       # phi = rho_l / (2 pi eps_0) ln(r_minus / r_plus), V
    r_p = np.hypot(X + d, Y)
    r_m = np.hypot(X - d, Y)
    return rho_l / (2 * np.pi * eps_0) * np.log(r_m / r_p)

E_exact = 2 * rho_l / (2 * np.pi * eps_0) * d / (d**2 + y_p**2)   # E_x at probe, V/m
errs_E = []
for n in [61, 121, 241]:                                  # dx = 1, 0.5, 0.25 mm
    x, y, X, Y = grid2d(-L_box, L_box, -L_box, L_box, n, n)
    phi = potential(X, Y)
    dx = x[1] - x[0]
    i = (n - 1) // 2                                      # column of x = 0
    j = int(round((y_p + L_box) / dx))                     # row of y = y_p
    E_x = -(phi[j, i + 1] - phi[j, i - 1]) / (2 * dx)      # central difference
    errs_E.append(abs(E_x - E_exact) / E_exact)
errs_E = np.array(errs_E)
p_E = np.log2(errs_E[:-1] / errs_E[1:])
# END electric

# BEGIN thermal
def plate(X, Y, n_max=199):  # series solution of Laplace's equation, degC
    theta = np.zeros_like(X)
    for n in range(1, n_max + 1, 2):                      # odd terms only
        k = n * np.pi / W
        s_n = np.exp(k * (Y - W)) * (1 - np.exp(-2 * k * Y)) / (1 - np.exp(-2 * n * np.pi))
        theta += 4 / (n * np.pi) * np.sin(k * X) * s_n    # s_n = sinh(kY)/sinh(kW)
    return T_c + (T_h - T_c) * theta

T_centre = plate(np.array([W / 2]), np.array([W / 2]))[0]
T_centre_exact = T_c + (T_h - T_c) / 4                   # by superposition
# END thermal

# BEGIN optical
z_R = np.pi * w_0**2 / lam_0                              # Rayleigh range, m

def irradiance(r, z):      # W/m^2
    w = w_0 * np.sqrt(1 + (z / z_R)**2)
    return 2 * P / (np.pi * w**2) * np.exp(-2 * r**2 / w**2)

errs_P = []
for z in [0.0, 2 * z_R]:
    w = w_0 * np.sqrt(1 + (z / z_R)**2)
    r = np.linspace(0, 4 * w, n_beam)
    P_num = np.trapezoid(irradiance(r, z) * 2 * np.pi * r, r)   # power through the plane
    errs_P.append(abs(P_num - P) / P)
# END optical

# BEGIN semiconductor
from scipy.special import k0                              # modified Bessel K_0
D_n = k_B * T_K / e * mu_n                                # Einstein relation, m^2/s
L_n = np.sqrt(D_n * tau_n)                                # diffusion length, m
Gamma = P_abs * lam_s / (h_P * c_0)                       # pairs generated per second, 1/s

def excess(r):             # dn(r) = Gamma / (2 pi D_n d_w) K_0(r / L_n), 1/m^3
    return Gamma / (2 * np.pi * D_n * d_w) * k0(r / L_n)

# (i) carrier balance: recombination over the whole wafer equals generation
r = np.linspace(0, 30 * L_n, 30001)
integrand = np.zeros_like(r)
integrand[1:] = excess(r[1:]) / tau_n * 2 * np.pi * r[1:] * d_w   # r K_0 -> 0 at r = 0
bal_err = abs(np.trapezoid(integrand, r) - Gamma) / Gamma
# (ii) the five-point Laplacian of the gridded field at (L_n, 0) against dn / L_n^2
errs_S = []
for m in [10, 20, 40]:                                    # nodes per diffusion length
    h_g = L_n / m
    xs = L_n + h_g * np.array([-1, 0, 1]); ys = h_g * np.array([-1, 0, 1])
    Xg, Yg = np.meshgrid(xs, ys)
    U = excess(np.hypot(Xg, Yg))
    lap = (U[1, 2] + U[1, 0] + U[2, 1] + U[0, 1] - 4 * U[1, 1]) / h_g**2
    errs_S.append(abs(lap - U[1, 1] / L_n**2) / (U[1, 1] / L_n**2))
errs_S = np.array(errs_S)
p_S = np.log2(errs_S[-2] / errs_S[-1])
dn_Ln = excess(L_n)
# END semiconductor

put("ch02.field.epszero", eps_0, unit=r"\farad\per\metre", digits=11)
put("ch02.field.rhol", rho_l, unit=r"\nano\coulomb\per\metre", scale=1e-9, digits=2)
put("ch02.field.d", d, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch02.field.L", L_box, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch02.field.yp", y_p, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch02.field.Eexact", E_exact, unit=r"\volt\per\metre", digits=4)
for n in [61, 121, 241]:
    put(f"ch02.field.dx{n}", 2 * L_box / (n - 1), unit=r"\milli\metre", scale=1e-3, digits=2)
for n, e in zip([61, 121, 241], errs_E):
    put(f"ch02.field.errE{n}", e, digits=3, rtol=1e-6)
put("ch02.field.pE", p_E[-1], fixed=2, rtol=1e-5)
put("ch02.field.W", W, unit=r"\milli\metre", scale=1e-3, digits=3)
put("ch02.field.Th", T_h, unit=r"\degreeCelsius", digits=3)
put("ch02.field.Tc", T_c, unit=r"\degreeCelsius", digits=2)
put("ch02.field.Tcentre", T_centre, unit=r"\degreeCelsius", fixed=4)
put("ch02.field.Tcentreexact", T_centre_exact, unit=r"\degreeCelsius", fixed=1)
put("ch02.field.lam", lam_0, unit=r"\micro\metre", scale=1e-6, digits=2)
put("ch02.field.wzero", w_0, unit=r"\micro\metre", scale=1e-6, digits=2)
put("ch02.field.P", P, unit=r"\milli\watt", scale=1e-3, digits=2)
put("ch02.field.zR", z_R, unit=r"\milli\metre", scale=1e-3, digits=3)
put("ch02.field.errPzero", errs_P[0], digits=2, rtol=1e-4, atol=1e-14)
put("ch02.field.errPtwo", errs_P[1], digits=2, rtol=1e-4, atol=1e-14)
put("ch02.field.nbeam", n_beam, fixed=0)
put("ch02.field.NA", N_A, unit=r"\per\cubic\metre", digits=2)
put("ch02.field.NAcm", N_A * 1e-6, unit=r"\per\cubic\centi\metre", digits=2)
put("ch02.field.mun", mu_n, unit=r"\square\metre\per\volt\per\second", digits=2)
put("ch02.field.T", T_K, unit=r"\kelvin", digits=3)
put("ch02.field.taun", tau_n, unit=r"\micro\second", scale=1e-6, digits=3)
put("ch02.field.dw", d_w, unit=r"\micro\metre", scale=1e-6, digits=2)
put("ch02.field.Pabs", P_abs, unit=r"\micro\watt", scale=1e-6, digits=2)
put("ch02.field.lams", lam_s, unit=r"\nano\metre", scale=1e-9, digits=4)
put("ch02.field.Dn", D_n, unit=r"\square\centi\metre\per\second", scale=1e-4, digits=3)
put("ch02.field.Ln", L_n, unit=r"\micro\metre", scale=1e-6, digits=3)
put("ch02.field.dwoverLn", d_w / L_n, digits=2)
put("ch02.field.Gamma", Gamma, unit=r"\per\second", digits=3)
put("ch02.field.dnLn", dn_Ln, unit=r"\per\cubic\metre", digits=3)
put("ch02.field.inj", dn_Ln / N_A, digits=2)
put("ch02.field.balerr", bal_err, digits=1, rtol=0.5, atol=1e-9)
for m, e_ in zip([10, 20, 40], errs_S):
    put(f"ch02.field.errS{m}", e_, digits=3, rtol=1e-5)
put("ch02.field.pS", p_S, fixed=2, rtol=1e-5)
check(abs(p_E[-1] - 2) < 0.05, "ch02_wp4_fields.py: abs(p_E[-1] - 2) < 0.05")
check(abs(T_centre - T_centre_exact) < 1e-9, "ch02_wp4_fields.py: abs(T_centre - T_centre_exact) < 1e-9")
check(max(errs_P) < 1e-4, "ch02_wp4_fields.py: max(errs_P) < 1e-4")
check(bal_err < 1e-5 and abs(p_S - 2) < 0.05, "ch02_wp4_fields.py: bal_err < 1e-5 and abs(p_S - 2) < 0.05")
check(dn_Ln / N_A < 0.1 and d_w / L_n < 0.1, "ch02_wp4_fields.py: low injection; thin wafer")

# figure (Python only): the four fields as heatmaps with contours
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
fig, axs = plt.subplots(2, 2, figsize=(5.3, 5.0))

# (a) potential, equipotentials and field lines
x, y, X, Y = grid2d(-L_box, L_box, -L_box, L_box, 241, 241)
phi = potential(X, Y)
Ey, Ex = np.gradient(-phi, y, x)                          # numerical field from the grid
ax = axs[0, 0]
lim = np.percentile(np.abs(phi), 97)
from matplotlib.colors import LinearSegmentedColormap
light = LinearSegmentedColormap.from_list("light", plt.cm.gray(np.linspace(0.45, 1.0, 256)))
im = ax.pcolormesh(X * 1e3, Y * 1e3, np.clip(phi, -lim, lim), cmap=light,
                   shading="auto", rasterized=True)
ax.contour(X * 1e3, Y * 1e3, phi, levels=np.linspace(-lim, lim, 13)[1:-1],
           colors="k", linewidths=0.4)
ax.streamplot(x * 1e3, y * 1e3, Ex, Ey, color="k", linewidth=0.5, density=0.9,
              arrowsize=0.6)
ax.plot([-d * 1e3], [0], "o", ms=6, mfc="white", mec="k")
ax.plot([d * 1e3], [0], "o", ms=6, mfc="white", mec="k")
ax.text(-d * 1e3, 0, "+", ha="center", va="center", fontsize=7)
ax.text(d * 1e3, 0, r"$-$", ha="center", va="center", fontsize=7)
ax.set_aspect("equal")
ax.set_xlabel(r"$x$ / mm"); ax.set_ylabel(r"$y$ / mm")
ax.set_title(r"(a) potential and field lines", fontsize=8)
fig.colorbar(im, ax=ax, label=r"$\varphi$ / V", shrink=0.85)

# (b) plate temperature and isotherms
x, y, X, Y = grid2d(0, W, 0, W, 101, 101)
T = plate(X, Y)
ax = axs[0, 1]
im = ax.pcolormesh(X * 1e3, Y * 1e3, T, cmap="gray_r", shading="auto",
                   vmin=T_c, vmax=T_h, rasterized=True)
cs = ax.contour(X * 1e3, Y * 1e3, T, levels=[25, 30, 40, 50, 60, 80], colors="k",
                linewidths=0.5)
for t_ in ax.clabel(cs, fontsize=6, fmt="%d", inline_spacing=2):
    t_.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.6))
ax.plot([W / 2 * 1e3], [W / 2 * 1e3], "k+", ms=6)
ax.set_aspect("equal")
ax.set_xlabel(r"$x$ / mm"); ax.set_ylabel(r"$y$ / mm")
ax.set_title(r"(b) plate temperature", fontsize=8)
fig.colorbar(im, ax=ax, label=r"$T$ / $^\circ$C", shrink=0.85)

# (c) beam irradiance in the (z, x) plane
z = np.linspace(-3 * z_R, 3 * z_R, 301)
r = np.linspace(-4 * w_0, 4 * w_0, 201)
Z, Rr = np.meshgrid(z, r)
I = irradiance(Rr, Z)
ax = axs[1, 0]
im = ax.pcolormesh(Z * 1e3, Rr * 1e6, I / I.max(), cmap="gray_r", shading="auto",
                   rasterized=True)
ax.contour(Z * 1e3, Rr * 1e6, I / I.max(), levels=[np.exp(-2), 0.25, 0.5, 0.75],
           colors="k", linewidths=0.5)
ax.plot(z * 1e3, w_0 * np.sqrt(1 + (z / z_R)**2) * 1e6, "k--", lw=0.7)
ax.plot(z * 1e3, -w_0 * np.sqrt(1 + (z / z_R)**2) * 1e6, "k--", lw=0.7)
ax.set_xlabel(r"$z$ / mm"); ax.set_ylabel("$x$ / \u00b5m")
ax.set_title(r"(c) Gaussian beam", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.85, label=r"$\mathcal{I}/\mathcal{I}_\mathrm{max}$")

# (d) excess-carrier density around the light spot, log scale
s_ = np.linspace(-3, 3, 241)                              # coordinates / L_n
Xs, Ys = np.meshgrid(s_, s_)
rr = np.maximum(np.hypot(Xs, Ys), 0.02)                   # the point source is singular
dens = np.log10(excess(rr * L_n) * 1e-6)                  # log10(dn / cm^-3)
ax = axs[1, 1]
im = ax.pcolormesh(Xs, Ys, dens, cmap="gray_r", shading="auto", vmin=9, vmax=14,
                   rasterized=True)
cs = ax.contour(Xs, Ys, dens, levels=[10, 11, 12, 13], colors="k", linewidths=0.5)
ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, ls="--", lw=0.7, color="k"))
ax.set_aspect("equal")
ax.set_xlabel(r"$x / L_n$"); ax.set_ylabel(r"$y / L_n$")
ax.set_title(r"(d) wafer", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.85, label=r"$\log_{10}(\Delta n$ / cm$^{-3})$")

fig.tight_layout()
fig.savefig(figure_path("ch02_fields.pdf"), dpi=600)
