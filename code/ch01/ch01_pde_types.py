"""Section 1.x -- Three kinds of PDE: diffusion, waves and equilibrium, from exact solutions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check, figure_path

# BEGIN given
# (a) heat equation: a line of heat laid down by a laser in a silicon wafer
k, rho, c_p = 148.0, 2330.0, 712.0     # silicon at 300 K (Appendix B)
k_hot, c_p_hot = 25.7, 967.0          # silicon at 1200 K (Appendix B, Incropera Table A.1)
s_0 = 1e-3                             # initial Gaussian half-width, m
dT_0 = 50.0                            # initial peak rise, K
t_heat = [0.0, 10e-3, 40e-3]           # snapshot times, s
# (b) wave equation: a voltage pulse on a lossless coaxial line
c_0, eps_r = 299792458.0, 2.25         # speed of light, PE dielectric
w_p, V_p = 0.1, 1.0                    # pulse half-width (m), peak (V)
t_wave = [0.0, 2e-9, 4e-9]             # snapshot times, s
# (c) Laplace equation: square box, lid at V_lid, other sides at 0 V
V_lid = 100.0                          # V
# END given

# BEGIN solve
D = k / (rho * c_p)                                    # thermal diffusivity
D_hot = k_hot / (rho * c_p_hot)                        # the same at 1200 K
def heat(x, t):                                        # exact: Gaussian spreads
    s2 = s_0**2 + 2 * D * t
    return dT_0 * s_0 / np.sqrt(s2) * np.exp(-x**2 / (2 * s2))
x = np.linspace(-30e-3, 30e-3, 12001)
peak_40 = heat(0.0, t_heat[-1])
area = [np.trapezoid(heat(x, t), x) for t in t_heat]    # heat content per length
area_err = max(abs(a - area[0]) / area[0] for a in area)

v = c_0 / np.sqrt(eps_r)                               # wave speed
def wave(z, t):                                        # d'Alembert, released at rest
    g = lambda s: V_p * np.exp(-s**2 / (2 * w_p**2))
    return 0.5 * (g(z - v * t) + g(z + v * t))
z = np.linspace(-1.2, 1.2, 4801)
u4 = wave(z, t_wave[-1])
z_peak = v * t_wave[-1]                                # distance travelled by each half
check(abs(abs(z[np.argmax(u4)]) - z_peak) <= z[1] - z[0], "the computed peak sits there")
amp_ratio = u4.max() / V_p

def box(xx, yy, n_terms):                              # Fourier series, odd n only
    u = 0.0
    for n in range(1, 2 * n_terms, 2):
        a = n * np.pi
        # sinh(a y)/sinh(a) written without overflow
        r = np.exp(a * (yy - 1)) * (1 - np.exp(-2 * a * yy)) / (1 - np.exp(-2 * a))
        u = u + 4 * V_lid / a * r * np.sin(a * xx)
    return u
centre = [box(0.5, 0.5, n) for n in (1, 2, 3, 50)]
# END solve

put("ch01.pde.D", D, unit=r"\square\milli\metre\per\second", scale=1e-6, digits=3)
put("ch01.pde.Dhot", D_hot, unit=r"\square\milli\metre\per\second", scale=1e-6, digits=3)
put("ch01.pde.Dratio", D / D_hot, digits=2)
put("ch01.pde.epsr", eps_r, digits=3)
put("ch01.pde.szero", s_0, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch01.pde.dTzero", dT_0, unit=r"\kelvin", digits=2)
put("ch01.pde.theat", t_heat[-1], unit=r"\milli\second", scale=1e-3, digits=2)
put("ch01.pde.peak", peak_40, unit=r"\kelvin", digits=3)
put("ch01.pde.v", v, unit=r"\metre\per\second", digits=3)
put("ch01.pde.twave", t_wave[-1], unit=r"\nano\second", scale=1e-9, digits=2)
put("ch01.pde.zpeak", z_peak, unit=r"\metre", digits=3, rtol=1e-3)
put("ch01.pde.amp", amp_ratio, digits=3, rtol=1e-6)
put("ch01.pde.Vlid", V_lid, unit=r"\volt", digits=3)
for n, c in zip((1, 2, 3, 50), centre):
    put(f"ch01.pde.centre{n}", c, unit=r"\volt", digits=4)
for n, c in zip((1, 3), (centre[0], centre[2])):
    put(f"ch01.pde.cerr{n}", abs(c - V_lid / 4), unit=r"\volt", digits=2, rtol=1e-6)
put("ch01.pde.cerr50", abs(centre[-1] - V_lid / 4), unit=r"\volt", digits=1, bound=1e-12)
check(area_err < 1e-6 and abs(centre[-1] - V_lid / 4) < 1e-9, "check failed: area_err < 1e-6 and abs(centre[-1] - V_lid / 4) < 1e-9")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 3, figsize=(5.4, 2.1))   # printed at full linewidth
for t, st in zip(t_heat, ("-", "--", ":")):
    ax[0].plot(x * 1e3, heat(x, t), "k", ls=st, lw=1.1, label=f"{t*1e3:.0f} ms")
ax[0].set_xlim(-10, 10); ax[0].set_xlabel("$x$ / mm"); ax[0].set_ylabel(r"$\theta$ / K")
ax[0].legend(frameon=False, fontsize=7, handlelength=2.5, loc="upper right")
for t, st in zip(t_wave, ("-", "--", ":")):
    ax[1].plot(z, wave(z, t), "k", ls=st, lw=1.1, label=f"{t*1e9:.0f} ns")
ax[1].set_xlabel("$z$ / m"); ax[1].set_ylabel("$v$ / V")
ax[1].legend(frameon=False, fontsize=7, handlelength=2.5, loc="upper right")
g = np.linspace(0, 1, 101)
X, Y = np.meshgrid(g, g)
U = box(X, Y, 60); U[-1, :] = V_lid
pc = ax[2].pcolormesh(X, Y, U, cmap="Greys", shading="auto", vmin=0, vmax=V_lid)
cs = ax[2].contour(X, Y, U, levels=[5, 10, 25, 50, 75], colors="k", linewidths=0.6)
ax[2].clabel(cs, fontsize=7, fmt="%d V")
ax[2].set_aspect("equal"); ax[2].set_xticks([0, 1]); ax[2].set_yticks([0, 1])
ax[2].set_xlabel("$x/L$"); ax[2].set_ylabel("$y/L$")
for a, lab in zip(ax, "abc"):                       # panel letters; the caption names the panels
    a.set_title(f"({lab})", fontsize=8, loc="left")
fig.tight_layout()
fig.savefig(figure_path("ch01_pde_types.pdf"))
