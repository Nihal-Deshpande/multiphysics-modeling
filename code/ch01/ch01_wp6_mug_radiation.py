"""Worked Problem 1.6 -- How much of the mug's heat leaves by radiation? (thermal)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from scipy.integrate import quad
from bookio import put, check
from first_order import time_to_reach
from rk4 import rk4_fixed

# BEGIN given
m, c_p, A = 0.30, 4190.0, 0.035     # the mug of Worked Problem 1.2
h_total = 10.0                      # its combined coefficient, W/(m^2 K)
T_0, T_inf, T_drink = 85.0, 21.0, 60.0     # degC
eps = 0.92                          # glazed porcelain at 300 K, Cengel & Ghajar Table A-18
sigma = 5.670374419e-8              # Stefan-Boltzmann constant, W/(m^2 K^4)
dT_meter = 1.0                      # thermometer uncertainty, K
# END given

# BEGIN solve
K = 273.15
Ti, C_th = T_inf + K, m * c_p
h_rad = 4 * eps * sigma * Ti**3                 # radiation linearised at room temperature
h_c = h_total - h_rad                           # the convective part of Ch. 1's coefficient
loss = lambda T: A * (h_c * (T - T_inf) + eps * sigma * ((T + K)**4 - Ti**4))   # W

t_full = quad(lambda T: C_th / loss(T), T_drink, T_0, epsabs=1e-12, epsrel=1e-12)[0]
t_lin = time_to_reach(T_drink, T_0, T_inf, C_th / (h_total * A))          # Ch. 1 model
T_mid = 0.5 * ((T_0 + T_drink) / 2 + K + Ti)                              # mean of surface and room
h_mid = h_c + 4 * eps * sigma * T_mid**3                                  # linearised in the middle
t_mid = time_to_reach(T_drink, T_0, T_inf, C_th / (h_mid * A))

share_start = eps * sigma * ((T_0 + K)**4 - Ti**4) * A / loss(T_0)       # radiated fraction at 85 degC
dt_meter = dT_meter * C_th / loss(T_drink)      # time the thermometer cannot resolve, s

n_rk = 400                                      # RK4 steps for the cross-check
t, y = rk4_fixed(lambda t, y: -loss(y) / C_th, t_full, [T_0], n_rk)     # cross-check
T_end_err = abs(y[-1, 0] - T_drink)             # K
# END solve

put("ch01.rad.eps", eps, digits=2)
put("ch01.rad.hrad", h_rad, unit=r"\watt\per\square\metre\per\kelvin", digits=3)
put("ch01.rad.hc", h_c, unit=r"\watt\per\square\metre\per\kelvin", digits=3)
put("ch01.rad.share", share_start, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-6)
put("ch01.rad.tfull", t_full, unit=r"\second", digits=4, rtol=1e-8)
put("ch01.rad.tlin", t_lin, unit=r"\second", digits=4)
put("ch01.rad.tmid", t_mid, unit=r"\second", digits=4)
put("ch01.rad.errlin", t_lin / t_full - 1, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-6)
put("ch01.rad.errmid", t_mid / t_full - 1, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-5)
put("ch01.rad.hmid", h_mid, unit=r"\watt\per\square\metre\per\kelvin", digits=3)
put("ch01.rad.nrk", n_rk, digits=3)
Tend_bound = 1e-10                              # rounding level, K
check(T_end_err < Tend_bound, "check failed: T_end_err < Tend_bound")
put("ch01.rad.Tenderr", T_end_err, unit=r"\kelvin", digits=1, bound=Tend_bound)
put("ch01.rad.dTmeter", dT_meter, unit=r"\kelvin", digits=2)
put("ch01.rad.dtmeter", dt_meter, unit=r"\second", digits=2, rtol=1e-6)
check(abs(y[-1, 0] - T_drink) < 1e-6, "RK4 reaches 60 degC at t_full")
check(abs(t_mid - t_full) < abs(t_lin - t_full), "linearising in the middle is better")
check(abs(t_mid - t_full) < dt_meter < abs(t_lin - t_full), "check failed: abs(t_mid - t_full) < dt_meter < abs(t_lin - t_full)")
