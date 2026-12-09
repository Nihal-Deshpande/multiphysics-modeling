"""Worked Problem 2.5 -- Choosing a time step for an electronics module (thermal)."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "common"))
sys.path.insert(0, str(here.parent / "ch01"))
import numpy as np
from bookio import put, check
from euler import euler_fixed
from rk4 import rk4_fixed

# BEGIN given
P = 50.0                    # power switched on at t = 0, W
C_1, R_1 = 2.0, 0.5         # die and base plate: J/K, K/W to the heatsink
C_2, R_2 = 400.0, 0.5       # heatsink: J/K, K/W to the air
budget = 1.0                # thermocouple accuracy, K
share = 0.1                 # the solver may use a tenth of it
# typical specifications quoted in Section 2.9 (error budget)
spec_R = 0.01               # resistor tolerance, 1 % class
spec_C = 0.10               # ceramic capacitor tolerance, 10 % class
spec_TC = 1.5               # type K thermocouple, IEC 60584-1 class 1, K
# END given

# BEGIN solve
A = np.array([[-1 / (R_1 * C_1), 1 / (R_1 * C_1)],
              [1 / (R_1 * C_2), -(1 / R_1 + 1 / R_2) / C_2]])
src = np.array([P / C_1, 0.0])
rhs = lambda t, th: A @ th + src                       # th: rises above ambient, K
lam, V = np.linalg.eig(A)                              # A = V diag(lam) V^-1
tau_fast, tau_slow = np.sort(-1.0 / lam.real)
t_end = 5 * tau_slow                                   # run until it has settled
th_ss = np.linalg.solve(A, -src)                       # final rises, K


def max_error(solver, n_steps):
    t, th = solver(rhs, t_end, [0.0, 0.0], n_steps)
    c = np.linalg.solve(V, th_ss)                      # modal amplitudes of the start
    die = th_ss[0] - (V[0] * c * np.exp(np.outer(t, lam))).sum(axis=1).real
    return np.max(np.abs(th[:, 0] - die))              # die temperature


tol = share * budget
plan = {}
for name, solver, q in (("euler", euler_fixed, 1), ("rk4", rk4_fixed, 4)):
    n_0 = int(np.ceil(t_end / (0.5 * tau_fast)))       # trial run: dt = tau_fast/2
    e_0 = max_error(solver, n_0)
    n_pred = int(np.ceil(n_0 * (e_0 / tol)**(1 / q)))  # from error = K dt^q
    n_need, e_need = n_pred, max_error(solver, n_pred)
    while e_need > tol:                                # verify; refine if the model failed
        n_need = int(np.ceil(1.25 * n_need))
        e_need = max_error(solver, n_need)
    plan[name] = (n_0, e_0, n_pred, n_need, e_need)
# END solve

put("ch02.step.P", P, unit=r"\watt", digits=2)
put("ch02.step.Cone", C_1, unit=r"\joule\per\kelvin", digits=1)
put("ch02.step.Rone", R_1, unit=r"\kelvin\per\watt", digits=1)
put("ch02.step.Ctwo", C_2, unit=r"\joule\per\kelvin", digits=3)
put("ch02.step.Rtwo", R_2, unit=r"\kelvin\per\watt", digits=1)
put("ch02.step.budget", budget, unit=r"\kelvin", digits=1)
put("ch02.step.specR", spec_R, unit=r"\percent", scale=1e-2, digits=1)
put("ch02.step.specC", spec_C, unit=r"\percent", scale=1e-2, digits=2)
put("ch02.step.specTC", spec_TC, unit=r"\kelvin", digits=2)
put("ch02.step.rss", np.sqrt(1 + 0.1**2), fixed=3)    # total with a numerical share of 0.1
# property change over the 50 K rise (300 -> 350 K), linear between the
# 300 K and 400 K rows of Incropera Tables A.1 (Cu, Al, Si)
cp_cu, cp_al, cp_si, k_si = (385.0, 397.0), (903.0, 949.0), (712.0, 790.0), (148.0, 98.9)
rel = lambda p: (p[1] - p[0]) / 2 / p[0]          # relative change at 350 K
put("ch02.step.dcpcu", rel(cp_cu), unit=r"\percent", scale=1e-2, digits=2)
put("ch02.step.dcpal", rel(cp_al), unit=r"\percent", scale=1e-2, digits=2)
put("ch02.step.dcpsi", rel(cp_si), unit=r"\percent", scale=1e-2, digits=2)
put("ch02.step.dksi", -rel(k_si), unit=r"\percent", scale=1e-2, digits=2)
put("ch02.step.tol", tol, unit=r"\kelvin", digits=1)
put("ch02.step.taufast", tau_fast, unit=r"\second", digits=3)
put("ch02.step.tauslow", tau_slow, unit=r"\second", digits=3)
put("ch02.step.tend", t_end, unit=r"\minute", scale=60.0, digits=3)
put("ch02.step.thdie", th_ss[0], unit=r"\kelvin", digits=3)
put("ch02.step.ratio", tau_slow / tau_fast, digits=3)
for name, (n_0, e_0, n_pred, n_need, e_need) in plan.items():
    put(f"ch02.step.{name}npred", n_pred, fixed=0)
    put(f"ch02.step.{name}nzero", n_0, fixed=0)
    put(f"ch02.step.{name}ezero", e_0, unit=r"\kelvin", digits=2, rtol=1e-6)
    put(f"ch02.step.{name}n", n_need, fixed=0)
    put(f"ch02.step.{name}dt", t_end / n_need, unit=r"\milli\second", scale=1e-3, digits=2)
    put(f"ch02.step.{name}e", e_need, unit=r"\kelvin", digits=2, rtol=1e-6)
    check(e_need <= tol, "ch02_wp5_step_choice.py: the plan meets the budget")
put("ch02.step.speedup", plan["euler"][3] / plan["rk4"][3], digits=2)
