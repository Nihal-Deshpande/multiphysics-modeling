"""Worked Problem 1.2 -- A mug of coffee cooling on a desk (thermal)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check
from first_order import first_order_response, time_to_reach

# BEGIN given
m = 0.30          # mass of coffee (treated as water), kg
c_p = 4190.0      # c_p of saturated water at 70 degC (near the mean coffee temperature), Cengel & Ghajar Table A-9 (Appendix B), J/(kg K)
h = 10.0          # combined convection + radiation coefficient, W/(m^2 K)
A = 0.035         # surface area losing heat, m^2
T_0 = 85.0        # initial temperature, degC
T_inf = 21.0      # room temperature, degC
T_drink = 60.0    # comfortable drinking temperature, degC
C_mug = 300.0     # heat capacity of a ceramic mug (neglected in the model), J/K
# END given

# BEGIN solve
C_th = m * c_p                     # heat capacity, J/K
R_th = 1.0 / (h * A)               # thermal resistance to the room, K/W
tau = R_th * C_th                  # time constant, s
t_drink = time_to_reach(T_drink, T_0, T_inf, tau)

# energy check: heat lost through the surface = drop in stored energy
N_pts = 10001
t = np.linspace(0.0, t_drink, N_pts)
T = first_order_response(t, T_0, T_inf, tau)
Phi = (T - T_inf) / R_th                       # heat flow rate to room, W
Q_surface = np.trapezoid(Phi, t)               # heat lost, J
Q_stored = C_th * (T_0 - T_drink)              # drop in stored energy, J
balance = (Q_surface - Q_stored) / Q_stored

# size of the neglected mug wall (pre-warmed mug that follows the coffee)
tau_wall = R_th * (C_th + C_mug)
t_drink_wall = time_to_reach(T_drink, T_0, T_inf, tau_wall)
# sensitivity to h: t_drink is proportional to 1/h; +-20 % in h
t_drink_hhi = time_to_reach(T_drink, T_0, T_inf, C_th / (1.2 * h * A))
t_drink_hlo = time_to_reach(T_drink, T_0, T_inf, C_th / (0.8 * h * A))
# END solve

put("ch01.mug.m", m, unit=r"\kilo\gram", digits=2)
put("ch01.mug.cp", c_p, unit=r"\joule\per\kilo\gram\per\kelvin", digits=4)
put("ch01.mug.h", h, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch01.mug.A", A, unit=r"\square\metre", digits=2)
put("ch01.mug.Tzero", T_0, unit=r"\degreeCelsius", digits=2)
put("ch01.mug.Tinf", T_inf, unit=r"\degreeCelsius", digits=2)
put("ch01.mug.Tdrink", T_drink, unit=r"\degreeCelsius", digits=2)
put("ch01.mug.Cth", C_th, unit=r"\joule\per\kelvin", digits=4)
put("ch01.mug.Rth", R_th, unit=r"\kelvin\per\watt", digits=3)
put("ch01.mug.tau", tau, unit=r"\second", digits=4)
put("ch01.mug.taumin", tau, unit=r"\minute", scale=60.0, digits=3)
put("ch01.mug.tdrink", t_drink, unit=r"\second", digits=4)
put("ch01.mug.tdrinkmin", t_drink, unit=r"\minute", scale=60.0, digits=3)
put("ch01.mug.Qstored", Q_stored, unit=r"\kilo\joule", scale=1e3, digits=3)
put("ch01.mug.Qsurface", Q_surface, unit=r"\kilo\joule", scale=1e3,
    digits=3, rtol=1e-7)
put("ch01.mug.balance", abs(balance), digits=2, atol=1e-12)
put("ch01.mug.Npts", N_pts, digits=5)
put("ch01.mug.Cmug", C_mug, unit=r"\joule\per\kelvin", digits=2)
put("ch01.mug.Cmugfrac", C_mug / C_th, unit=r"\percent", scale=1e-2, digits=2)
put("ch01.mug.tauwallmin", tau_wall, unit=r"\minute", scale=60.0, digits=3)
put("ch01.mug.tdwallmin", t_drink_wall, unit=r"\minute", scale=60.0, digits=3)
put("ch01.mug.tdhhimin", t_drink_hhi, unit=r"\minute", scale=60.0, digits=2)
put("ch01.mug.tdhlomin", t_drink_hlo, unit=r"\minute", scale=60.0, digits=2)

# validation: the build stops if the balance check fails
check(abs(balance) < 1e-6, "balance check failed")
