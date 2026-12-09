"""Worked Problem 2.1 -- Euler's method on the RC circuit: measuring the order."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check
from euler import euler_fixed

# BEGIN given
V_s = 5.0         # source voltage, V
R = 10e3          # resistance, ohm
C = 100e-9        # capacitance, F
# END given

# BEGIN solve
tau = R * C                                    # time constant, s
t_end = 5 * tau                                # simulate five time constants

def rhs(t, y):                                 # C dv/dt = (V_s - v) / R
    return np.array([(V_s - y[0]) / (R * C)])

Ns = [10, 20, 40, 80, 160, 320, 640]           # number of steps
errs = []
for N in Ns:
    t, y = euler_fixed(rhs, t_end, [0.0], N)
    v_exact = V_s * (1.0 - np.exp(-t / tau))
    errs.append(np.max(np.abs(y[:, 0] - v_exact)))   # max-norm error, V
errs = np.array(errs)
p = np.log2(errs[:-1] / errs[1:])              # observed order, each halving
# END solve

# BEGIN unstable
h_big = 2.5 * tau                              # a step larger than 2 tau
g = 1.0 - h_big / tau                          # Euler's growth factor per step
t, y = euler_fixed(rhs, 20 * h_big, [0.0], 20)
v_20 = y[-1, 0]                                # voltage after 20 steps, V
# END unstable

put("ch02.euler.Vs", V_s, unit=r"\volt", digits=2)
put("ch02.euler.R", R, unit=r"\kilo\ohm", scale=1e3, digits=2)
put("ch02.euler.C", C, unit=r"\nano\farad", scale=1e-9, digits=3)
put("ch02.euler.tau", tau, unit=r"\milli\second", scale=1e-3, digits=3)
for N, e in zip(Ns, errs):
    put(f"ch02.euler.dt{N}", t_end / N, unit=r"\micro\second", scale=1e-6, digits=5)  # exact: 5000/N us
    put(f"ch02.euler.err{N}", e, unit=r"\milli\volt", scale=1e-3, digits=3, rtol=1e-7)
for N, q in zip(Ns[1:], p):
    put(f"ch02.euler.p{N}", q, fixed=3, rtol=1e-6)
put("ch02.euler.ratio", errs[-2] / errs[-1], fixed=3, rtol=1e-6)
put("ch02.euler.g", g, fixed=1)
put("ch02.euler.big", h_big / tau, digits=2)
put("ch02.euler.vtwenty", v_20, unit=r"\volt", digits=3, rtol=1e-7)
check(abs(p[-1] - 1.0) < 0.01, "ch02_wp1_euler_rc.py: first order, as theory says")
check(abs(v_20 - V_s) > 1e3, "ch02_wp1_euler_rc.py: the large step blows up")
