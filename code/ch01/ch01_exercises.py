"""Chapter 1 exercises -- givens and answers (answers go to Appendix A)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check
from first_order import first_order_response, time_to_reach

# BEGIN solve
# 1.1 time constant of an RC pair
R1, C1 = 4.7e3, 2.2e-6
tau1 = R1 * C1
# 1.2 fraction of the temperature excess left after two time constants
frac2 = first_order_response(2.0, 1.0, 0.0, 1.0)
# 1.3 time for a 470 uF capacitor to charge from 0 V to 9 V via 1 kOhm from 12 V
R3, C3, Vs3, V3 = 1.0e3, 470e-6, 12.0, 9.0
t3 = time_to_reach(V3, 0.0, Vs3, R3 * C3)
# 1.4 glass thickness for 10 % internal transmittance
alpha4, T4 = 200.0, 0.10
d4 = time_to_reach(T4, 1.0, 0.0, 1.0 / alpha4)
# 1.5 photoconductor: time for the excess density to fall to 1 %
tau5 = 2.0e-6
t5 = time_to_reach(0.01, 1.0, 0.0, tau5)
# 1.6 power resistor on a board: self-heating with a heat source
P6, Rth6, Cth6, Tamb6, band6 = 0.5, 60.0, 0.5, 25.0, 1.0
T6_final = Tamb6 + P6 * Rth6
tau6 = Rth6 * Cth6
t6 = time_to_reach(T6_final - band6, Tamb6, T6_final, tau6)
# END solve

put("ch01.ex.R1", R1, unit=r"\kilo\ohm", scale=1e3, digits=2)
put("ch01.ex.C1", C1, unit=r"\micro\farad", scale=1e-6, digits=2)
put("ch01.ex.tau1", tau1, unit=r"\milli\second", scale=1e-3, digits=4)
put("ch01.ex.frac2", frac2, unit=r"\percent", scale=1e-2, digits=3)
put("ch01.ex.R3", R3, unit=r"\kilo\ohm", scale=1e3, digits=1)
put("ch01.ex.C3", C3, unit=r"\micro\farad", scale=1e-6, digits=3)
put("ch01.ex.Vs3", Vs3, unit=r"\volt", digits=2)
put("ch01.ex.V3", V3, unit=r"\volt", digits=1)
put("ch01.ex.t3", t3, unit=r"\second", digits=3)
put("ch01.ex.alpha4", alpha4, unit=r"\per\metre", digits=3)
put("ch01.ex.T4", T4, unit=r"\percent", scale=1e-2, digits=2)
put("ch01.ex.d4", d4, unit=r"\milli\metre", scale=1e-3, digits=3)
put("ch01.ex.tau5", tau5, unit=r"\micro\second", scale=1e-6, digits=1)
put("ch01.ex.t5", t5, unit=r"\micro\second", scale=1e-6, digits=3)
put("ch01.ex.P6", P6, unit=r"\watt", digits=1)
put("ch01.ex.Rth6", Rth6, unit=r"\kelvin\per\watt", digits=2)
put("ch01.ex.Cth6", Cth6, unit=r"\joule\per\kelvin", digits=1)
put("ch01.ex.Tamb6", Tamb6, unit=r"\degreeCelsius", digits=2)
put("ch01.ex.band6", band6, unit=r"\kelvin", digits=1)
put("ch01.ex.T6final", T6_final, unit=r"\degreeCelsius", digits=2)
put("ch01.ex.tau6", tau6, unit=r"\second", digits=2)
put("ch01.ex.t6", t6, unit=r"\second", digits=3)

# BEGIN solve8
# 1.8 resistance that makes the RLC circuit of WP 1.5 critically damped
L8, C8 = 10e-3, 100e-9
R8 = 2.0 * np.sqrt(L8 / C8)
# END solve8
put("ch01.ex.L8", L8, unit=r"\milli\henry", scale=1e-3, digits=2)
put("ch01.ex.C8", C8, unit=r"\nano\farad", scale=1e-9, digits=3)
put("ch01.ex.R8", R8, unit=r"\ohm", digits=3)

# ---- programming exercises added in S3 ------------------------------------
from ch01_solutions import bisect, number_of_groups, energy_balance
from rk4 import rk4_fixed
from fdtd1d import fdtd_glass
from scipy.linalg import null_space

# BEGIN ex6
# 1.6 the resistor again, now integrated with RK4 and compared with the exact curve
n6 = 200                                          # steps over 5 time constants
t, y = rk4_fixed(lambda t, y: (P6 - (y - Tamb6) / Rth6) / Cth6, 5 * tau6, [Tamb6], n6)
err6 = np.max(np.abs(y[:, 0] - (T6_final + (Tamb6 - T6_final) * np.exp(-t / tau6))))
# END ex6
check(err6 < 1e-6, "check failed: err6 < 1e-6")

# BEGIN ex7
# 1.7 Pi theorem as linear algebra: columns dn, g, tau_n, t; rows L M T I Th N
D7 = np.array([[-3, -3, 0, 0], [0, 0, 0, 0], [0, -1, 1, 1],
               [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
rank7 = np.linalg.matrix_rank(D7)
groups7 = number_of_groups(D7)
basis7 = null_space(D7)                           # orthonormal basis of the groups
v_a = np.array([1, -1, -1, 0])                    # dn / (g tau_n)
v_b = np.array([0, 0, -1, 1])                     # t / tau_n
# END ex7
check(groups7 == 2 and basis7.shape[1] == 2, "check failed: groups7 == 2 and basis7.shape[1] == 2")
check(not np.any(D7 @ v_a) and not np.any(D7 @ v_b), "both dimensionless")
check(np.linalg.matrix_rank(np.column_stack([basis7, v_a, v_b])) == 2, "and span it")

# BEGIN ex8
# 1.8 critical damping found numerically, then checked with RK4
zeta = lambda R: R / 2.0 * np.sqrt(C8 / L8)
R8_num = bisect(lambda R: zeta(R) - 1.0, 1.0, 1e4)
rhs8 = lambda t, y: np.array([y[1] / C8, (5.0 - R8_num * y[1] - y[0]) / L8])
t, y = rk4_fixed(rhs8, 20 * np.sqrt(L8 * C8) * 2 * np.pi, [0.0, 0.0], 20000)
over8 = np.max(y[:, 0]) / 5.0 - 1.0               # relative overshoot of v_C
# END ex8
check(abs(R8_num / R8 - 1) < 1e-9 and over8 < 1e-9, "check failed: abs(R8_num / R8 - 1) < 1e-9 and over8 < 1e-9")

# BEGIN ex9
# 1.9 the balance as a test: it passes on the model, and fails without the resistor
R9, C9, Vs9 = 10e3, 100e-9, 5.0
t = np.linspace(0, 20 * R9 * C9, 20001)
v = Vs9 * (1 - np.exp(-t / (R9 * C9)))
res9_ok = energy_balance(t, v, R9, C9, Vs9)
res9_bad = energy_balance(t, v, R9, C9, Vs9, include_resistor=False)
# END ex9
check(abs(res9_ok) < 1e-6 and res9_bad > 0.4, "check failed: abs(res9_ok) < 1e-6 and res9_bad > 0.4")

# BEGIN ex12
# 1.12 FDTD with a higher index: does it still reproduce Fresnel?
n12, c12 = 2.0, 40
R12, T12, d12_grid, _, _ = fdtd_glass(n12, 0.6 / 20e-6, 1e-6, c12, 20e-6)
RF12 = ((n12 - 1) / (n12 + 1))**2
err12 = (R12 - RF12) / RF12
R12b = fdtd_glass(n12, 0.6 / 20e-6, 1e-6, 2 * c12, 20e-6)[0]   # twice the cells
err12b = (R12b - RF12) / RF12
ratio12 = err12 / err12b                          # about 4: the grid error dominates
# END ex12
check(abs(err12) < 0.05 and 3.5 < ratio12 < 4.5, "check failed: abs(err12) < 0.05 and 3.5 < ratio12 < 4.5")

put("ch01.ex.n6", n6, fixed=0)
put("ch01.ex.err6", err6, unit=r"\kelvin", digits=2, rtol=1e-6, atol=1e-12)
put("ch01.ex.rank7", rank7, fixed=0)
put("ch01.ex.groups7", groups7, fixed=0)
put("ch01.ex.R8num", R8_num, unit=r"\ohm", digits=4, rtol=1e-9)
put("ch01.ex.R9", R9, unit=r"\kilo\ohm", scale=1e3, digits=2)
put("ch01.ex.res9ok", res9_ok, digits=2, rtol=1e-4, atol=1e-12)
put("ch01.ex.res9bad", res9_bad, fixed=3, rtol=1e-6)
put("ch01.ex.n12", n12, digits=2)
put("ch01.ex.RF12", RF12, fixed=4)
put("ch01.ex.R12", R12, fixed=4, rtol=1e-6)
put("ch01.ex.err12", err12, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-5)
put("ch01.ex.err12b", err12b, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-5)
put("ch01.ex.ratio12", ratio12, fixed=2, rtol=1e-5)

# ---- exercises for the S4 sections (small approximations) ------------------
from ch01_solutions import maclaurin_exp, diode_small_signal, radiation_equals_convection
# BEGIN s4
# 1.13 order of the error of the Maclaurin polynomials of exp
p13 = [np.log2(abs(maclaurin_exp(0.01, n) - np.exp(0.01))
               / abs(maclaurin_exp(0.005, n) - np.exp(0.005))) for n in (1, 2, 3)]
# 1.14 diode at 1 mA: largest |dV| for which dV/r_d is within 10 % of the exact change
# (relative to the exact change), for either sign of dV
err14 = lambda dV: abs(diode_small_signal(1e-3, dV)[1] / diode_small_signal(1e-3, dV)[0] - 1) - 0.1
dV14 = min(bisect(err14, 1e-6, 0.02), bisect(lambda d: err14(-d), 1e-6, 0.02))
# 1.15 surface temperature at which radiation equals fan convection, and the
# radiation share at 80 degC for a glazed-porcelain (eps 0.92) and a polished-aluminium (0.05) surface
hc15, eps15, eps15b, Tinf15, Ts15 = 25.0, 0.92, 0.05, 21.0, 80.0
sig15 = 5.670374419e-8
T15 = radiation_equals_convection(hc15, eps15, Tinf15 + 273.15) - 273.15
def share15(eps):
    q_r = eps * sig15 * ((Ts15 + 273.15)**4 - (Tinf15 + 273.15)**4)
    return q_r / (q_r + hc15 * (Ts15 - Tinf15))
s15, s15b = share15(eps15), share15(eps15b)
# END s4
check(all(abs(p - (n + 1)) < 0.05 for p, n in zip(p13, (1, 2, 3))), "check failed: all(abs(p - (n + 1)) < 0.05 for p, n in zip(p13, (1, 2, 3)))")
put("ch01.ex.pthirteen", p13[2], fixed=2, rtol=1e-5)
put("ch01.ex.pthirteena", p13[0], fixed=2, rtol=1e-5)
put("ch01.ex.pthirteenb", p13[1], fixed=2, rtol=1e-5)
put("ch01.ex.dV14", dV14, unit=r"\milli\volt", scale=1e-3, digits=2, rtol=1e-6)
put("ch01.ex.T15", T15, unit=r"\degreeCelsius", digits=3, rtol=1e-8)
put("ch01.ex.hc15", hc15, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch01.ex.eps15", eps15, digits=2)
put("ch01.ex.epsb15", eps15b, digits=1)
put("ch01.ex.epspaint15", 0.90, digits=2)   # white paint, Cengel & Ghajar Table A-18
put("ch01.ex.epsanod15", 0.8, digits=1)     # anodised aluminium, same table
put("ch01.ex.Tinf15", Tinf15, unit=r"\degreeCelsius", digits=2)
put("ch01.ex.Ts15", Ts15, unit=r"\degreeCelsius", digits=2)
put("ch01.ex.share15", s15, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-8)
put("ch01.ex.shareb15", s15b, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-8)
put("ch01.ex.Ib14", 1e-3, unit=r"\milli\ampere", scale=1e-3, digits=1)
put("ch01.ex.Vs8", 5.0, unit=r"\volt", digits=2)
put("ch01.ex.eps11", 0.92, digits=2)

from ch01_solutions import compound_fraction, cf_below, heat_peak, box_centre
# BEGIN s5
# 1.16 steps for (1 - 1/n)^n to be within 0.1 % of exp(-1)
n16 = 1
while (np.exp(-1) - compound_fraction(n16)) / np.exp(-1) >= 1e-3:
    n16 += 1
# 1.17 capacitor of WP 1.1 charged from 0 V: CF below 1 % of the PI, in units of tau
t17 = cf_below(1.0, 1.0, 1.0, 0.0, 0.01)
# 1.18 time for the peak of the silicon heat pulse to halve
D18 = 148.0 / (2330.0 * 712.0)
t18 = 3 * (1e-3)**2 / (2 * D18)
check(abs(heat_peak(0, t18, 1e-3, D18, 50.0) - 25.0) < 1e-9, "check failed: abs(heat_peak(0, t18, 1e-3, D18, 50.0) - 25.0) < 1e-9")
# 1.19 odd terms for the box centre to be within 1 uV of 25 V
n19 = 1
while abs(box_centre(n19) - 25.0) >= 1e-6:
    n19 += 1
# END s5
put("ch01.ex.n16", n16, fixed=0)
put("ch01.ex.t17", t17, digits=3)
put("ch01.ex.t18", t18, unit=r"\milli\second", scale=1e-3, digits=3)
put("ch01.ex.n19", n19, fixed=0)
