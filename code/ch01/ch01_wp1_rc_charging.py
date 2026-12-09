"""Worked Problem 1.1 -- Charging a capacitor through a resistor (electrical)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check
from first_order import first_order_response, time_to_reach

# BEGIN given
V_s = 5.0        # source voltage, V
R = 10e3         # resistance, ohm
C = 100e-9       # capacitance, F
v_0 = 0.0        # capacitor voltage at t = 0, V
# END given

# BEGIN solve
tau = R * C                                    # time constant, s
v_tau = first_order_response(tau, v_0, V_s, tau)
t_99 = time_to_reach(0.99 * V_s, v_0, V_s, tau)

# energy bookkeeping over a long run (20 tau ~ fully charged)
n_end, N_pts = 20, 20001             # grid: N_pts points from 0 to n_end tau
t = np.linspace(0.0, n_end * tau, N_pts)
v = first_order_response(t, v_0, V_s, tau)
i = (V_s - v) / R                              # current, A
E_source = np.trapezoid(V_s * i, t)            # energy delivered by source, J
E_resistor = np.trapezoid(i**2 * R, t)         # energy turned into heat, J
E_cap = 0.5 * C * v[-1]**2                     # energy stored, J
balance = (E_source - E_resistor - E_cap) / E_source
# END solve

put("ch01.rc.Vs", V_s, unit=r"\volt", digits=2)
put("ch01.rc.R", R, unit=r"\kilo\ohm", scale=1e3, digits=2)
put("ch01.rc.C", C, unit=r"\nano\farad", scale=1e-9, digits=3)
put("ch01.rc.tau", tau, unit=r"\milli\second", scale=1e-3, digits=3)
put("ch01.rc.vtau", v_tau, unit=r"\volt", digits=3)
put("ch01.rc.vtaufrac", v_tau / V_s, unit=r"\percent", scale=1e-2, digits=3)
put("ch01.rc.t99", t_99, unit=r"\milli\second", scale=1e-3, digits=3)
put("ch01.rc.t99overtau", t_99 / tau, digits=3)
put("ch01.rc.Esource", E_source, unit=r"\micro\joule", scale=1e-6, digits=4,
    rtol=1e-7)
put("ch01.rc.Eresistor", E_resistor, unit=r"\micro\joule", scale=1e-6,
    digits=4, rtol=1e-7)
put("ch01.rc.Ecap", E_cap, unit=r"\micro\joule", scale=1e-6, digits=4)
put("ch01.rc.balance", abs(balance), digits=2, atol=1e-12)
put("ch01.rc.nend", n_end, digits=2)
put("ch01.rc.Npts", N_pts, digits=5)
put("ch01.rc.dtfrac", n_end / (N_pts - 1), digits=2)

# validation: the build stops if the balance check fails
check(abs(balance) < 1e-6, "balance check failed")
