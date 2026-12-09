"""Worked Problem 3.5 -- When one temperature is not enough: cooling a water-filled sphere."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import check, put, figure_path

# BEGIN given
r_o = 22e-3                           # radius, m
k, rho, c = 0.613, 997.0, 4179.0      # water near 300 K (Appendix data)
h = 10.0                              # still air in a refrigerator, W/(m^2 K)
T_i, T_inf, T_goal = 25.0, 4.0, 10.0  # degC
n_terms = 40
eps = 0.96                            # emissivity of a hen's eggshell (Bjorn et al. 2016)
sigma_SB = 5.670374419e-8             # Stefan-Boltzmann constant, W/(m^2 K^4)
# END given


# BEGIN solve
def sphere_roots(Bi, n):
    """First n roots of 1 - z cot z = Bi, one in each ((j-1) pi, j pi), by bisection."""
    g = lambda x: 1 - x * np.cos(x) / np.sin(x) - Bi
    z = np.zeros(n)
    for j in range(1, n + 1):
        a, b = (j - 1) * np.pi + 1e-9, j * np.pi - 1e-9
        for _ in range(200):
            m = (a + b) / 2
            if g(m) > 0:
                b = m
            else:
                a = m
        z[j - 1] = (a + b) / 2
    return z


alpha = k / (rho * c)
Bi = h * r_o / k                      # Biot number on the radius (series)
Bi_lump = h * (r_o / 3) / k           # Biot number on V/A (lumped test)
z = sphere_roots(Bi, n_terms)
Cn = 4 * (np.sin(z) - z * np.cos(z)) / (2 * z - np.sin(2 * z))


def centre(t):
    return np.sum(Cn * np.exp(-z**2 * alpha * t / r_o**2))


def mean(t):
    return np.sum(3 * Cn * np.exp(-z**2 * alpha * t / r_o**2)
                  * (np.sin(z) - z * np.cos(z)) / z**3)


def surface(t):
    return np.sum(Cn * np.exp(-z**2 * alpha * t / r_o**2) * np.sin(z) / z)


theta_goal = (T_goal - T_inf) / (T_i - T_inf)
tau = rho * c * (r_o / 3) / h          # lumped time constant
t_lump = tau * np.log(1 / theta_goal)
a, b = 0.0, 20 * tau                   # bisection in time for the centre
for _ in range(200):
    m = (a + b) / 2
    if centre(m) > theta_goal:
        a = m
    else:
        b = m
t_centre = (a + b) / 2
T_mean_at = T_inf + (T_i - T_inf) * mean(t_centre)
T_surf_at = T_inf + (T_i - T_inf) * surface(t_centre)
T_c_lump = T_inf + (T_i - T_inf) * centre(t_lump)
# radiative share of h, linearised about the mean of the start and the fridge
T_lin = (T_i + T_inf) / 2 + 273.15
h_rad = 4 * eps * sigma_SB * T_lin**3
h_conv = h - h_rad
# the lumped model as a model of the mean: temperature and time error at t_centre
T_mean_lump = T_inf + (T_i - T_inf) * np.exp(-t_centre / tau)
t_mean_lump = tau * np.log(1 / mean(t_centre))       # lumped time to the exact mean value
# one-term series: relative error at the centre against the full series
one_term = lambda Fo: Cn[0] * np.exp(-z[0]**2 * Fo)
full = lambda Fo: np.sum(Cn * np.exp(-z**2 * Fo))
err_one = {F: abs(one_term(F) / full(F) - 1) for F in (0.05, 0.2)}
Fo_centre = alpha * t_centre / r_o**2
# END solve

put("ch03.egg.r", r_o, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch03.egg.h", h, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch03.egg.Ti", T_i, unit=r"\degreeCelsius", digits=2)
put("ch03.egg.Tinf", T_inf, unit=r"\degreeCelsius", digits=1)
put("ch03.egg.Tgoal", T_goal, unit=r"\degreeCelsius", digits=2)
put("ch03.egg.alpha", alpha, unit=r"\square\metre\per\second", digits=3)
put("ch03.egg.Bi", Bi, digits=3)
put("ch03.egg.Bilump", Bi_lump, digits=3)
put("ch03.egg.zone", z[0], digits=4)
put("ch03.egg.Cone", Cn[0], digits=4)
put("ch03.egg.tau", tau / 60, unit=r"\minute", digits=3)
put("ch03.egg.tlump", t_lump / 60, unit=r"\minute", digits=3)
put("ch03.egg.tcentre", t_centre / 60, unit=r"\minute", digits=3, rtol=1e-8)
put("ch03.egg.Tmean", T_mean_at, unit=r"\degreeCelsius", digits=3, rtol=1e-8)
put("ch03.egg.Tsurf", T_surf_at, unit=r"\degreeCelsius", digits=3, rtol=1e-8)
put("ch03.egg.Tclump", T_c_lump, unit=r"\degreeCelsius", digits=3, rtol=1e-8)
put("ch03.egg.ratio", t_centre / t_lump, digits=3, rtol=1e-8)
put("ch03.egg.pct", (t_centre / t_lump - 1) * 100, unit=r"\percent", digits=2, rtol=1e-7)
put("ch03.egg.eps", eps, digits=2)
put("ch03.egg.Tlin", T_lin, unit=r"\kelvin", digits=5)
put("ch03.egg.meandiff", T_mean_at - T_mean_lump, unit=r"\kelvin", digits=2, rtol=1e-7)
put("ch03.egg.meantpct", (1 - t_mean_lump / t_centre) * 100, unit=r"\percent", digits=2, rtol=1e-7)
put("ch03.egg.hrad", h_rad, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch03.egg.hconv", h_conv, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch03.egg.onefive", err_one[0.05] * 100, unit=r"\percent", digits=2, rtol=1e-7)
put("ch03.egg.onetwo", err_one[0.2] * 100, unit=r"\percent", digits=2, rtol=1e-7)
put("ch03.egg.Focentre", Fo_centre, digits=2, rtol=1e-8)
check(abs(centre(0.0) - 1) < 0.05 and t_centre > t_lump and Fo_centre > 0.2,
      "ch03_wp5_egg: abs(centre(0.0) - 1) < 0.05 and t_centre > t_lump and Fo_centre > 0.2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.2))
ts = np.linspace(1.0, 2.2 * t_centre, 300)
T = lambda fn: [T_inf + (T_i - T_inf) * fn(tt) for tt in ts]
ax[0].plot(ts / 60, T(centre), "k", lw=1.2, label="centre (series)")
ax[0].plot(ts / 60, T(mean), "k--", lw=1.0, label="mean (series)")
ax[0].plot(ts / 60, T(surface), "k:", lw=1.0, label="surface (series)")
ax[0].plot(ts / 60, T_inf + (T_i - T_inf) * np.exp(-ts / tau), color="0.55", lw=1.0,
           label="lumped")
ax[0].axhline(T_goal, color="0.7", lw=0.6)
ax[0].set_xlabel(r"$t$ / min"); ax[0].set_ylabel(r"$T$ / $^\circ$C")
ax[0].set_title("(a) temperatures in time", fontsize=8)
ax[0].legend(frameon=False, fontsize=7)
rs = np.linspace(0, 1, 100)
for frac, st in ((0.25, "-"), (0.5, "--"), (1.0, ":")):
    tt = frac * t_centre
    prof = [T_inf + (T_i - T_inf) * np.sum(Cn * np.exp(-z**2 * alpha * tt / r_o**2)
            * np.sinc(z * x / np.pi)) for x in rs]
    ax[1].plot(rs * r_o * 1e3, prof, "k", ls=st, lw=1.0, label=f"t = {tt/60:.0f} min")
ax[1].set_xlabel(r"$r$ / mm"); ax[1].set_ylabel(r"$T$ / $^\circ$C")
ax[1].set_title("(b) profiles across the radius", fontsize=8)
ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(figure_path("ch03_sphere.pdf"))
