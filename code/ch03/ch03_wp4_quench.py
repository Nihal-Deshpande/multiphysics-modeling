"""Worked Problem 3.4 -- Cooling a steel ball in oil: is one temperature enough?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from scipy.integrate import solve_ivp, quad
from bookio import check, put

# BEGIN given
d = 10e-3                          # ball diameter, m
h = 500.0                          # oil bath, W/(m^2 K)
T_i, T_oil, T_safe = 300.0, 40.0, 100.0   # degC
# AISI 1010 carbon steel, Incropera et al. Table A.1 (rho taken constant)
rho = 7832.0                       # kg/m^3
T_tab = np.array([300.0, 400.0, 600.0])     # K
c_tab = np.array([434.0, 487.0, 559.0])     # J/(kg K)
k_tab = np.array([63.9, 58.7, 48.8])        # W/(m K)
# END given

# BEGIN solve
T_mean = (T_i + T_safe) / 2 + 273.15        # mean body temperature, K
c = np.interp(T_mean, T_tab, c_tab)         # properties at the mean temperature
k = np.interp(T_mean, T_tab, k_tab)
k_min = np.interp(T_i + 273.15, T_tab, k_tab)   # lowest k met during the cooling
L_c = d / 6                        # V/A of a sphere
Bi = h * L_c / k
Bi_max = h * L_c / k_min
tau = rho * c * L_c / h
f = lambda t, T: -(T - T_oil) / tau
hit = lambda t, T: T[0] - T_safe
hit.terminal, hit.direction = True, -1
s = solve_ivp(f, (0, 10 * tau), [T_i], method="RK45", events=hit, rtol=1e-10, atol=1e-10)
t_safe = s.t_events[0][0]
t_exact = tau * np.log((T_i - T_oil) / (T_safe - T_oil))
Q = rho * c * np.pi * d**3 / 6 * (T_i - T_safe)   # heat given to the oil until then
# check of the mean-temperature rule: c_p(T) interpolated along the cooling
fT = lambda t, T: -h * (T - T_oil) / (rho * L_c * np.interp(T[0] + 273.15, T_tab, c_tab))
sT = solve_ivp(fT, (0, 10 * tau), [T_i], method="RK45", events=hit, rtol=1e-10, atol=1e-10)
t_var = sT.t_events[0][0]
# the same model with the 300 K properties
tau_300 = rho * c_tab[0] * L_c / h
t_300 = tau_300 * np.log((T_i - T_oil) / (T_safe - T_oil))
# the c_p(T) model is separable: t = int rho L_c c_p(T) / (h (T - T_oil)) dT
t_quad = quad(lambda T: rho * L_c * np.interp(T + 273.15, T_tab, c_tab) / (h * (T - T_oil)),
              T_safe, T_i, points=[400.0 - 273.15], epsabs=0, epsrel=1e-12)[0]
# END solve

put("ch03.q.d", d, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch03.q.h", h, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch03.q.Ti", T_i, unit=r"\degreeCelsius", digits=3)
put("ch03.q.Toil", T_oil, unit=r"\degreeCelsius", digits=2)
put("ch03.q.Tsafe", T_safe, unit=r"\degreeCelsius", digits=3)
put("ch03.q.Tmean", T_mean, unit=r"\kelvin", digits=3)
put("ch03.q.rho", rho, unit=r"\kilo\gram\per\cubic\metre", digits=4)
put("ch03.q.c", c, unit=r"\joule\per\kilo\gram\per\kelvin", digits=3)
put("ch03.q.k", k, unit=r"\watt\per\metre\per\kelvin", digits=3)
put("ch03.q.cthree", c_tab[0], unit=r"\joule\per\kilo\gram\per\kelvin", digits=3)
put("ch03.q.cfour", c_tab[1], unit=r"\joule\per\kilo\gram\per\kelvin", digits=3)
put("ch03.q.csix", c_tab[2], unit=r"\joule\per\kilo\gram\per\kelvin", digits=3)
put("ch03.q.kthree", k_tab[0], unit=r"\watt\per\metre\per\kelvin", digits=3)
put("ch03.q.kfour", k_tab[1], unit=r"\watt\per\metre\per\kelvin", digits=3)
put("ch03.q.ksix", k_tab[2], unit=r"\watt\per\metre\per\kelvin", digits=3)
put("ch03.q.TmeanC", T_mean - 273.15, unit=r"\degreeCelsius", digits=3)
put("ch03.q.quaderr", abs(t_quad - t_var) / t_var, digits=1, bound=1e-8)
put("ch03.q.Lc", L_c, unit=r"\milli\metre", scale=1e-3, digits=3)
put("ch03.q.Bi", Bi, digits=2)
put("ch03.q.Bimax", Bi_max, digits=2)
put("ch03.q.tau", tau, unit=r"\second", digits=3)
put("ch03.q.tsafe", t_safe, unit=r"\second", digits=3, rtol=1e-8)
put("ch03.q.err", abs(t_safe - t_exact) / t_exact, digits=1, bound=1e-10)
put("ch03.q.Q", Q, unit=r"\joule", digits=3)
put("ch03.q.tvar", t_var, unit=r"\second", digits=3, rtol=1e-7)
put("ch03.q.dvar", (t_safe / t_var - 1) * 100, unit=r"\percent", digits=2, rtol=1e-5)
put("ch03.q.tthree", t_300, unit=r"\second", digits=3)
put("ch03.q.dthree", (1 - t_300 / t_safe) * 100, unit=r"\percent", digits=2)
check(abs(t_safe - t_exact) < 1e-7 * t_exact and Bi_max < 0.1,
      "ch03_wp4_quench: abs(t_safe - t_exact) < 1e-7 * t_exact and Bi_max < 0.1")
check(abs(t_safe / t_var - 1) < 0.03,
      "ch03_wp4_quench: abs(t_safe / t_var - 1) < 0.03")
