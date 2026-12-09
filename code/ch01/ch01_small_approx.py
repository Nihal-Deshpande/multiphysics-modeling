"""Section 1.8 -- Small approximations: what a model leaves out, and when it may."""
import sys
from math import factorial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check
from ch01_solutions import bisect

# BEGIN taylor
def maclaurin_exp_neg(x, n):
    """n-th order Maclaurin polynomial of exp(-x)."""
    return sum((-x)**k / factorial(k) for k in range(n + 1))

xs, ns = [0.1, 0.5, 1.0], [1, 2, 3]
table = [[abs(maclaurin_exp_neg(x, n) - np.exp(-x)) / np.exp(-x) for x in xs] for n in ns]
# END taylor

# BEGIN limits
tol = 0.10                                   # accept a 10 % error, |approx - exact|/|exact|
# exponential at small argument, 1 - e^-x ~ x and e^x - 1 ~ x
x_lin = bisect(lambda x: x / (1 - np.exp(-x)) - 1 - tol, 1e-6, 1.0)
x_exp = bisect(lambda x: 1 - x / (np.exp(x) - 1) - tol, 1e-6, 1.0)
# radiation: T^4 - Tinf^4 ~ 4 Tinf^3 (T - Tinf); ratio exact/linear with u = dT/Tinf
ratio = lambda u: ((1 + u)**4 - 1) / (4 * u)
u_rad = bisect(lambda u: 1 - 1 / ratio(u) - tol, 1e-6, 1.0)
# diode: dV > 0 gives the error 1 - x/(e^x - 1), dV < 0 gives x/(1 - e^-x) - 1;
# the second reaches tol first, so it sets the symmetric limit |dV| < x_lin V_T
x_dio = min(x_lin, x_exp)
# END limits

# the four devices
tau_rc = 10e3 * 100e-9                       # RC of Worked Problem 1.1, s
T_inf = 21.0 + 273.15                        # room, K
dT_mug = 85.0 - 21.0                         # mug at the start, K
alpha_d = 200.0 * 3.0e-3                     # glass filter of Worked Problem 1.3
k_B, q_e = 1.380649e-23, 1.602176634e-19     # SI exact constants
T_dio = 300.0                                # diode temperature, K
V_T = k_B * T_dio / q_e                      # thermal voltage at T_dio, V

put("ch01.small.tol", tol, unit=r"\percent", scale=1e-2, digits=2)
for i, n in enumerate(ns):
    for j, x in enumerate(xs):
        put(f"ch01.small.e{n}x{j}", table[i][j], digits=2, rtol=1e-6)
put("ch01.small.xlin", x_lin, digits=2, rtol=1e-6)
put("ch01.small.xexp", x_exp, digits=2, rtol=1e-6)
put("ch01.small.trc", x_lin * tau_rc, unit=r"\micro\second", scale=1e-6, digits=2, rtol=1e-6)
put("ch01.small.urad", u_rad, digits=2, rtol=1e-6)
put("ch01.small.dTrad", u_rad * T_inf, unit=r"\kelvin", digits=2, rtol=1e-6)
put("ch01.small.dTmug", dT_mug, unit=r"\kelvin", digits=2)
put("ch01.small.radmug", 1 - 1 / ratio(dT_mug / T_inf), unit=r"\percent", scale=1e-2, digits=2)
put("ch01.small.alphad", alpha_d, digits=2)
put("ch01.small.thinerr", alpha_d / (1 - np.exp(-alpha_d)) - 1, unit=r"\percent", scale=1e-2, digits=2)
put("ch01.small.dthin", x_lin / 200.0, unit=r"\milli\metre", scale=1e-3, digits=2, rtol=1e-6)
put("ch01.small.T", T_dio, unit=r"\kelvin", digits=3)
put("ch01.small.VT", V_T, unit=r"\milli\volt", scale=1e-3, digits=4)
put("ch01.small.dv", x_dio * V_T, unit=r"\milli\volt", scale=1e-3, digits=2, rtol=1e-6)
check(table[2][0] < table[1][0] < table[0][0] < 1e-2, "more terms, smaller error")
check(all(table[i][0] < table[i][1] < table[i][2] for i in range(3)), "larger x, larger error")
check(x_lin < x_exp, "the negative side binds")
