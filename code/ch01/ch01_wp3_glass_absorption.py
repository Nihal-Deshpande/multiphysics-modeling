"""Worked Problem 1.3 -- A light pulse absorbed in a coloured glass filter (optical)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check
from first_order import first_order_response

# BEGIN given
E_p = 0.50        # pulse energy arriving at the front face, J
n_r = 1.50        # refractive index of the glass (front face uncoated)
alpha = 200.0     # absorption coefficient, 1/m
d = 3.0e-3        # thickness, m
a = 25.0e-3       # side of the square filter, m
rho = 2500.0      # density of glass, kg/m^3
c_p = 750.0       # specific heat capacity of soda-lime glass, J/(kg K) (Incropera A.3)
# END given

# BEGIN solve
R_F = ((n_r - 1.0) / (n_r + 1.0))**2           # front-face reflectance
delta = 1.0 / alpha                            # penetration depth, m
E_in = (1.0 - R_F) * E_p                       # energy entering the glass, J
T_int = first_order_response(d, 1.0, 0.0, delta)   # internal transmittance
E_T = E_in * T_int                             # leaves through the AR-coated back, J
E_abs = E_in - E_T                             # absorbed (exact), J

# check: add up the heat deposited layer by layer, alpha * E(x) dx
N_pts = 301
x = np.linspace(0.0, d, N_pts)
E_x = first_order_response(x, E_in, 0.0, delta)    # energy still travelling at x
E_abs_num = np.trapezoid(alpha * E_x, x)
err_abs = (E_abs_num - E_abs) / E_abs
balance = (E_p - R_F * E_p - E_abs_num - E_T) / E_p

# what the absorbed energy does to the filter (lumped, no losses)
C_th = rho * a * a * d * c_p                   # heat capacity, J/K
dT = E_abs / C_th                              # temperature rise, K
front_to_back = np.exp(alpha * d)              # heating density ratio
# END solve

put("ch01.glass.Ep", E_p, unit=r"\joule", digits=2)
put("ch01.glass.nr", n_r, digits=3)
put("ch01.glass.alpha", alpha, unit=r"\per\metre", digits=3)
put("ch01.glass.d", d, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch01.glass.a", a, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch01.glass.rho", rho, unit=r"\kilo\gram\per\cubic\metre", digits=4)
put("ch01.glass.cp", c_p, unit=r"\joule\per\kilo\gram\per\kelvin", digits=3)
put("ch01.glass.Npts", N_pts, digits=3)
put("ch01.glass.RF", R_F, digits=3)
put("ch01.glass.RFpct", R_F, unit=r"\percent", scale=1e-2, digits=2)
put("ch01.glass.delta", delta, unit=r"\milli\metre", scale=1e-3, digits=3)
put("ch01.glass.alphad", alpha * d, digits=2)
put("ch01.glass.Tint", T_int, digits=3)
put("ch01.glass.Ein", E_in, unit=r"\joule", digits=3)
put("ch01.glass.ER", R_F * E_p, unit=r"\joule", digits=3)
put("ch01.glass.ET", E_T, unit=r"\joule", digits=3)
put("ch01.glass.Eabs", E_abs, unit=r"\joule", digits=3)
put("ch01.glass.Eabsnum", E_abs_num, unit=r"\joule", digits=5, rtol=1e-8)
put("ch01.glass.errabs", abs(err_abs), digits=2, atol=1e-12)
put("ch01.glass.balance", abs(balance), digits=2, atol=1e-12)
put("ch01.glass.Cth", C_th, unit=r"\joule\per\kelvin", digits=3)
put("ch01.glass.dT", dT, unit=r"\milli\kelvin", scale=1e-3, digits=3)
put("ch01.glass.ratio", front_to_back, digits=3)

# validation: the build stops if the balance check fails
check(abs(balance) < 1e-6, "balance check failed")
