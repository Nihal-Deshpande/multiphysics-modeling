"""Chapter 2 exercises -- givens and answers (answers go to Appendix A)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check
from euler import euler_fixed

# Exercise 2.3: Euler on the mug of Worked Problem 1.2, ten steps per time constant
m, c_p, h, A, T_0, T_inf = 0.30, 4190.0, 10.0, 0.035, 85.0, 21.0  # c_p: water at 70 degC, Appendix B (Cengel Table A-9)
tau = m * c_p / (h * A)                                   # s
t, y = euler_fixed(lambda t, y: -(y - T_inf) / tau, tau, [T_0], 10)
T_exact = T_inf + (T_0 - T_inf) * np.exp(-1.0)
err3 = y[-1, 0] - T_exact                                 # K, at t = tau
put("ch02.ex.tau3", tau, unit=r"\minute", scale=60.0, digits=3)
put("ch02.ex.err3", err3, unit=r"\kelvin", digits=3)

# Exercise 2.4: an error of err4 at step dt; error at dt/4 for first and second order
err4 = 2.0e-3                                             # V
put("ch02.ex.errgiven4", err4, unit=r"\milli\volt", scale=1e-3, digits=2)
put("ch02.ex.first4", err4 / 4, unit=r"\milli\volt", scale=1e-3, digits=2)
put("ch02.ex.second4", err4 / 16, unit=r"\micro\volt", scale=1e-6, digits=3)

# Exercise 2.5: intervals for a relative error of 1e-6 in Worked Problem 2.2
V_s, R, C = 5.0, 10e3, 100e-9
tauRC = R * C
E_ex = 0.5 * C * V_s**2 * (1.0 - np.exp(-20.0))
def rel_err(N):
    t = np.linspace(0.0, 10 * tauRC, N + 1)
    return abs(np.trapezoid(R * (V_s / R * np.exp(-t / tauRC))**2, t) - E_ex) / E_ex
N5 = int(np.ceil(640 * np.sqrt(rel_err(640) / 1e-6)))     # from err ~ 1/N^2
put("ch02.ex.N5", N5, fixed=0)
put("ch02.ex.err5", rel_err(N5), digits=3, rtol=1e-6)
check(rel_err(N5) <= 1e-6 < rel_err(N5 - 50), "ch02_exercises.py: rel_err(N5) <= 1e-6 < rel_err(N5 - 50)")

# Exercise 2.4 (second part): the order from three runs, without the exact heat
def heat(N):
    t = np.linspace(0.0, 10 * tauRC, N + 1)
    return np.trapezoid(R * (V_s / R * np.exp(-t / tauRC))**2, t)
S4 = [heat(N) for N in (40, 80, 160)]
p4three = np.log2((S4[0] - S4[1]) / (S4[1] - S4[2]))
est4 = abs(S4[2] - S4[1]) / (2**2 - 1)                    # error estimate of S_160, p = 2
true4 = abs(S4[2] - E_ex)
put("ch02.ex.pthree4", p4three, fixed=3, rtol=1e-6)
put("ch02.ex.est4", est4 / E_ex, digits=2, rtol=1e-6)
put("ch02.ex.true4", true4 / E_ex, digits=2, rtol=1e-6)
check(abs(p4three - 2) < 0.05 and abs(est4 / true4 - 1) < 0.1, "ch02_exercises.py: abs(p4three - 2) < 0.05 and abs(est4 / true4 - 1) < 0.1")

# Exercise 2.8: Euler steps per period that keep LC energy growth below 1 % in 5 periods
n8 = 100
while (1.0 + (2 * np.pi / n8)**2)**(5 * n8) > 1.01:
    n8 += 1
put("ch02.ex.n8", n8, fixed=0)

# Exercise 2.11: plate with top AND bottom edges hot: centre by superposition
T_c, T_h = 20.0, 100.0                    # cold sides and hot edges, degC
T_centre11 = T_c + (T_h - T_c) / 2      # two plates, each giving half the rise
x11 = np.linspace(0.0, 1.0, 41)                 # plate of unit side, 41 x 41 nodes
X11, Y11 = np.meshgrid(x11, x11)
top = sum(4 / (n * np.pi) * np.sin(n * np.pi * X11) * np.sinh(n * np.pi * Y11)
          / np.sinh(n * np.pi) for n in range(1, 100, 2))   # hot top edge
both = T_c + (T_h - T_c) * (top + np.flipud(top))           # add a hot bottom edge
check(abs(both[20, 20] - T_centre11) < 1e-6, "ch02_exercises.py: abs(both[20, 20] - T_centre11) < 1e-6")
put("ch02.ex.Tcentre11", T_centre11, unit=r"\degreeCelsius", digits=2)

# ---- programming exercises added in S3 ------------------------------------
from ch02_solutions import (machine_eps, observed_order, midpoint_fixed,
                            euler_buggy, laplacian5, ladder, jet_rgb,
                            relative_luminance)

# BEGIN more
# 2.1 machine epsilon by halving
eps1 = machine_eps()
# 2.6 midpoint method on the RC circuit (tau = 1): observed order
def order_on(solver, f, exact, t_end):
    errs = []
    for N in [20, 40, 80, 160]:
        t, y = solver(f, t_end, [0.0], N)
        errs.append(np.max(np.abs(y[:, 0] - exact(t))))
    return observed_order(errs)[-1]
p6 = order_on(midpoint_fixed, lambda t, y: np.array([1.0 - y[0]]),
              lambda t: 1 - np.exp(-t), 5.0)
# 2.7 the order test finds a bug: y' = cos t
p7_good = order_on(euler_fixed, lambda t, y: np.array([np.cos(t)]), np.sin, 3.0)
p7_bug = order_on(euler_buggy, lambda t, y: np.array([np.cos(t)]), np.sin, 3.0)
# 2.9 index convention on a 4 x 3 grid
X, Y = np.meshgrid(np.arange(4.0), np.arange(3.0))
U9 = (X + 10 * Y)[2, 3]
# 2.10 five-point Laplacian of x^2 + y^2
xg = np.linspace(-1, 1, 21)
X, Y = np.meshgrid(xg, xg)
lap10 = np.mean(laplacian5(X**2 + Y**2, xg[1] - xg[0]))
# 2.12 fraction of a Gaussian beam's power inside the radius w
r = np.linspace(0, 1, 2001)                       # r / w
frac12 = np.trapezoid(4 * r * np.exp(-2 * r**2), r)
# 2.13 luminance of two colour maps: grey is monotonic, jet is not
xc = np.linspace(0.0, 1.0, 256)
Y_grey13 = relative_luminance(np.stack([xc, xc, xc], axis=-1))
Y_jet13 = relative_luminance(jet_rgb(xc))
xpeak13 = xc[np.argmax(Y_jet13)]                  # where jet is brightest
Ypeak13 = Y_jet13.max()
# 2.14 ladder of 10 segments with a Robin end (R_b = one segment, to 0 V)
chi_left14 = 1.0                                     # V
uN14 = ladder(10, chi_left14, "robin", 0.0, 1.0)[-1]
# END more
check(eps1 == np.finfo(float).eps, "ch02_exercises.py: eps1 == np.finfo(float).eps")
check(abs(p6 - 2) < 0.05 and abs(p7_good - 1) < 0.05 and abs(p7_bug) < 0.1, "ch02_exercises.py: abs(p6 - 2) < 0.05 and abs(p7_good - 1) < 0.05 and abs(p7_bug) < 0.1")
check(U9 == 23 and abs(lap10 - 4) < 1e-9 and abs(frac12 - (1 - np.exp(-2))) < 1e-6, "ch02_exercises.py: U9 == 23 and abs(lap10 - 4) < 1e-9 and abs(frac12 - (1 - np.exp(-2))) < 1e-6")
check(np.all(np.diff(Y_grey13) > 0) and not np.all(np.diff(Y_jet13) > 0), "ch02_exercises.py: np.all(np.diff(Y_grey13) > 0) and not np.all(np.diff(Y_jet13) > 0)")
check(abs(uN14 - 1 / 11) < 1e-12, "ch02_exercises.py: abs(uN14 - 1 / 11) < 1e-12")

put("ch02.ex.eps1", eps1, digits=3)
put("ch02.ex.p6", p6, fixed=2, rtol=1e-6)
put("ch02.ex.pgood7", p7_good, fixed=2, rtol=1e-6)
put("ch02.ex.pbug7", p7_bug, digits=1, bound=1e-12)
put("ch02.ex.U9", U9, fixed=0)
put("ch02.ex.lap10", lap10, fixed=6, rtol=1e-8)
put("ch02.ex.frac12", frac12, unit=r"\percent", scale=1e-2, digits=4, rtol=1e-8)
put("ch02.ex.xpeak13", xpeak13, digits=2, rtol=1e-9)
put("ch02.ex.Ypeak13", Ypeak13, digits=2, rtol=1e-9)
put("ch02.ex.uN14", uN14, unit=r"\volt", digits=4)
put("ch02.ex.uleft14", chi_left14, unit=r"\volt", digits=1)

# ---- exercises for the S4 sections (Taylor, coordinates, boundaries, step, solvers) --
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch01"))
from rk4 import rk4_fixed
from ch02_solutions import (central_difference, best_step, sphere_capacitance,
                            robin_face_temperature, steps_for_tolerance)

# BEGIN s4
# 2.15 central difference of sin at x = 0.5
errs15 = [abs(central_difference(np.sin, 0.5, dx) - np.cos(0.5)) for dx in 0.1 / 2.0**np.arange(4)]
p15 = observed_order(errs15)[-1]
# 2.16 best step for the central difference of cos at x = 1
dx16 = best_step(np.cos, -np.sin(1.0), 1.0)
# 2.17 spherical capacitor, a = 1 mm, b = 2 mm, vacuum
a17, b17 = 1e-3, 2e-3                              # radii, m
C17_exact = 4 * np.pi * 8.8541878188e-12 / (1 / a17 - 1 / b17)
errs17 = [abs(sphere_capacitance(a17, b17, 1.0, N) / C17_exact - 1) for N in (10, 20, 40)]
p17 = observed_order(errs17)[-1]
# 2.18 heater plate: right face at Bi = 1
T18 = robin_face_temperature(1.0)
# 2.19 the mug with RK4 to 0.05 K over five time constants
def err19(n):
    t, y = rk4_fixed(lambda t, y: -(y - T_inf) / tau, 5 * tau, [T_0], n)
    return np.max(np.abs(y[:, 0] - (T_inf + (T_0 - T_inf) * np.exp(-t / tau))))
n19 = steps_for_tolerance(err19, 5, 4, 0.05)
# 2.20 plain Gauss-Seidel (one node at a time) on the ladder, N = 40
N20 = 40; dx20 = 1.0 / N20; u20 = np.zeros(N20 + 1); n20 = 0
while True:
    n20 += 1
    for i in range(1, N20):
        u20[i] = 0.5 * (u20[i - 1] + u20[i + 1] + dx20**2)
    res = 1.0 + (u20[:-2] - 2 * u20[1:-1] + u20[2:]) / dx20**2
    if np.max(np.abs(res)) < 1e-8:
        break
# END s4
check(abs(p15 - 2) < 0.05 and abs(p17 - 2) < 0.05 and errs17[-1] < 1e-3, "ch02_exercises.py: abs(p15 - 2) < 0.05 and abs(p17 - 2) < 0.05 and errs17[-1] < 1e-3")
check(err19(n19) <= 0.05, "ch02_exercises.py: err19(n19) <= 0.05")
x20 = np.linspace(0, 1, N20 + 1)
check(np.max(np.abs(u20 - x20 * (1 - x20) / 2)) < 1e-6, "ch02_exercises.py: np.max(np.abs(u20 - x20 * (1 - x20) / 2)) < 1e-6")

put("ch02.ex.p15", p15, fixed=2, rtol=1e-6)
put("ch02.ex.dx16", dx16, digits=1, order=True)
put("ch02.ex.a17", a17, unit=r"\milli\metre", scale=1e-3, digits=1)
put("ch02.ex.b17", b17, unit=r"\milli\metre", scale=1e-3, digits=1)
put("ch02.ex.C17", C17_exact, unit=r"\pico\farad", scale=1e-12, digits=4)
put("ch02.ex.err17", errs17[-1], digits=2, rtol=1e-6)
put("ch02.ex.p17", p17, fixed=2, rtol=1e-6)
put("ch02.ex.T18", T18, unit=r"\degreeCelsius", digits=4)
put("ch02.ex.n19", n19, fixed=0)
put("ch02.ex.n20", n20, fixed=0)

from ch02_solutions import growth_factor, stability_limit, ab2_max_root
# BEGIN s5
# 2.22 largest stable step of RK4 for a filter with tau = 1 ms
tau22 = 1e-3                                       # s
dt22 = -stability_limit("rk4") * tau22
z22avg = stability_limit("fe_be_average")         # mean of the FE and BE results
# 2.23 z = -10: steps until |y| < 1e-3 for Crank-Nicolson and backward Euler
G_cn, G_be = growth_factor("crank_nicolson", -10.0).real, growth_factor("backward_euler", -10.0).real
n23cn = int(np.ceil(np.log(1e-3) / np.log(abs(G_cn))))
n23be = int(np.ceil(np.log(1e-3) / np.log(abs(G_be))))
# 2.24 FTCS: growth of the fastest grid mode per step at r = 0.6
g24 = abs(1 - 4 * 0.6)
# 2.25 AB2 stability limit on the negative real axis, by bisection
a, b = -2.0, -1e-6
for _ in range(200):
    m = (a + b) / 2
    a, b = (m, b) if ab2_max_root(m) > 1 else (a, m)
z25 = (a + b) / 2
# END s5
check(abs(z22avg - (-1 - np.sqrt(5))) < 1e-9, "ch02_exercises.py: abs(z22avg - (-1 - np.sqrt(5))) < 1e-9")
put("ch02.ex.tau22", tau22, unit=r"\milli\second", scale=1e-3, digits=1)
put("ch02.ex.zavg22", z22avg, fixed=3, rtol=1e-9)
put("ch02.ex.dt22", dt22, unit=r"\milli\second", scale=1e-3, digits=4, rtol=1e-8)
put("ch02.ex.Gcn23", G_cn, digits=3)
put("ch02.ex.Gbe23", G_be, digits=3)
put("ch02.ex.ncn23", n23cn, fixed=0)
put("ch02.ex.nbe23", n23be, fixed=0)
put("ch02.ex.g24", g24, digits=2)
put("ch02.ex.z25", z25, digits=3, rtol=1e-6)
