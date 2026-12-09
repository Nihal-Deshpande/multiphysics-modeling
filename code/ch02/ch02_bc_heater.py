"""Section 2.5 -- One heater plate, three boundary conditions (Dirichlet, Neumann, Robin)."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "common"))
import numpy as np
from bookio import put, figure_path, check

# BEGIN given
L = 10e-3          # plate thickness, m
k = 36.0           # dense high-purity alumina at 300 K (Appendix B, Incropera Table A.2), W/(m K)
q_V = 1.0e7        # heat generated per volume, W/m^3
T_0 = 20.0         # left face, clamped to a water-cooled plate, degC
T_inf = 20.0       # surroundings of the right face, degC
h = 1000.0         # water flowing along the right face (Robin case), W/(m^2 K)
N = 20             # intervals
# END given


# BEGIN solve
def plate(N, right, h=0.0):
    """Steady T(x) with T(0) = T_0 and a 'dirichlet', 'neumann' or 'robin' right face."""
    dx = L / N
    A = np.zeros((N + 1, N + 1)); b = np.full(N + 1, -q_V * dx**2 / k)
    A[0, 0] = 1.0; b[0] = T_0                          # Dirichlet on the left
    for i in range(1, N):                              # second difference
        A[i, i - 1:i + 2] = [1.0, -2.0, 1.0]
    if right == "dirichlet":
        A[N, N] = 1.0; b[N] = T_0
    else:                                              # ghost node T_{N+1} eliminated
        Bi_cell = h * dx / k                           # 0 for an insulated face
        A[N, N - 1:N + 1] = [2.0, -2.0 - 2.0 * Bi_cell]
        b[N] += -2.0 * Bi_cell * T_inf
    return np.linspace(0.0, L, N + 1), np.linalg.solve(A, b)


def exact(x, right, h=0.0):
    rise = q_V / (2 * k)
    if right == "dirichlet":
        return T_0 + rise * x * (L - x)
    Bi = h * L / k
    c1 = (q_V * L * (1 + Bi / 2) - h * (T_0 - T_inf)) / (k * (1 + Bi))
    return T_0 + c1 * x - rise * x**2                  # Bi = 0 gives the insulated face


results = {}
for right, hh in (("dirichlet", 0.0), ("neumann", 0.0), ("robin", h)):
    x, T = plate(N, right, hh)
    results[right] = (T, np.max(np.abs(T - exact(x, right, hh))))
# END solve

Bi = h * L / k
put("ch02.bc.L", L, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch02.bc.k", k, unit=r"\watt\per\metre\per\kelvin", digits=2)
put("ch02.bc.qV", q_V, unit=r"\watt\per\cubic\metre", digits=2)
put("ch02.bc.Tzero", T_0, unit=r"\degreeCelsius", digits=2)
put("ch02.bc.Tinf", T_inf, unit=r"\degreeCelsius", digits=2)
put("ch02.bc.h", h, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch02.bc.N", N, fixed=0)
put("ch02.bc.Bi", Bi, digits=2)
put("ch02.bc.rise", q_V * L**2 / (2 * k), unit=r"\kelvin", digits=3)
for right, key in (("dirichlet", "D"), ("neumann", "N"), ("robin", "R")):
    T, err = results[right]
    put(f"ch02.bc.Tmax{key}", T.max(), unit=r"\degreeCelsius", digits=3, rtol=1e-9)
    put(f"ch02.bc.Tright{key}", T[-1], unit=r"\degreeCelsius", digits=3, rtol=1e-9, atol=1e-9)
    check(err < 1e-9, "ch02_bc_heater.py: exact: the stencil is exact for a quadratic")
check(results["dirichlet"][0].max() < results["robin"][0].max() < results["neumann"][0].max(), "ch02_bc_heater.py: results['dirichlet'][0].max() < results['robin'][0].max() < results['neumann'][0].max()")

# figure: (a) the three conditions, (b) Robin swept with the Biot number
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.5))
xf = np.linspace(0, L, 200)
for right, hh, st, lab in (("dirichlet", 0, "-", "Dirichlet: $T = T_0$"),
                           ("neumann", 0, "--", "Neumann: insulated"),
                           ("robin", h, "-.", f"Robin: Bi = {Bi:.2f}")):
    ax[0].plot(xf * 1e3, exact(xf, right, hh), "k" + st, lw=1.0, label=lab)
    x, T = plate(N, right, hh)
    ax[0].plot(x * 1e3, T, "o", ms=2.5, mfc="white", mec="k", mew=0.6)
ax[0].set_xlabel(r"$x$ / mm"); ax[0].set_ylabel(r"$T$ / $^\circ$C")
ax[0].set_title("(a) one plate, three right faces", fontsize=8)
ax[0].legend(fontsize=6.5, frameon=False, loc="upper left")
for Bis, grey in ((0.01, "0.0"), (0.1, "0.2"), (1, "0.4"), (10, "0.6"), (100, "0.75")):
    ax[1].plot(xf * 1e3, exact(xf, "robin", Bis * k / L), color=grey, lw=1.0)
    ax[1].text(L * 1e3 * 1.02, exact(L, "robin", Bis * k / L), f"{Bis:g}",
               fontsize=6.5, va="center")
ax[1].set_xlabel(r"$x$ / mm")
ax[1].set_title("(b) Robin face, Bi from 0.01 to 100", fontsize=8)
ax[1].set_xlim(0, L * 1e3 * 1.15)
fig.tight_layout()
fig.savefig(figure_path("ch02_bc_heater.pdf"))
