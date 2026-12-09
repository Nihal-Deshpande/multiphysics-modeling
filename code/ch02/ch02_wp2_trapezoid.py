"""Worked Problem 2.2 -- How accurate is the trapezoidal rule? (Ch. 1's balance check)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check

# BEGIN given
V_s = 5.0         # source voltage, V
R = 10e3          # resistance, ohm
C = 100e-9        # capacitance, F
# END given

# BEGIN solve
tau = R * C
t_end = 10 * tau
E_exact = 0.5 * C * V_s**2 * (1.0 - np.exp(-2.0 * t_end / tau))  # heat in R, J

Ns = [10, 20, 40, 80, 160, 320, 640]
E_trap = []
for N in Ns:
    t = np.linspace(0.0, t_end, N + 1)
    i = V_s / R * np.exp(-t / tau)             # exact current, A
    E_trap.append(np.trapezoid(R * i**2, t))   # resistor heat, J
E_trap = np.array(E_trap)
err = np.abs(E_trap - E_exact) / E_exact       # relative error
p = np.log2(err[:-1] / err[1:])                # observed order

E_rich = (4.0 * E_trap[1:] - E_trap[:-1]) / 3.0   # Richardson: combine N and 2N
err_rich = np.abs(E_rich - E_exact) / E_exact
p_rich = np.log2(err_rich[:-1] / err_rich[1:])
# END solve

put("ch02.trap.Eexact", E_exact, unit=r"\micro\joule", scale=1e-6, digits=4)
for N, e in zip(Ns, err):
    put(f"ch02.trap.err{N}", e, digits=3, rtol=1e-6)
for N, q in zip(Ns[1:], p):
    put(f"ch02.trap.p{N}", q, fixed=3, rtol=1e-6)
for N, e in zip(Ns[1:], err_rich):
    put(f"ch02.trap.rich{N}", e, digits=3, rtol=1e-5, atol=1e-15)
put("ch02.trap.prich", p_rich[-2], fixed=2, rtol=1e-5)
check(abs(p[-1] - 2.0) < 0.01, "ch02_wp2_trapezoid.py: second order")
check(abs(p_rich[-2] - 4.0) < 0.05, "ch02_wp2_trapezoid.py: Richardson lifts it to fourth")
