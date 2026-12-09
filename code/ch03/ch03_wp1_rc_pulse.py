"""Worked Problem 3.1 -- A logic pulse through an RC filter: what reaches the receiver."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from scipy.integrate import solve_ivp
from bookio import check, put
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch02"))
from odesolvers import dp45

# BEGIN given
R, C = 1e3, 10e-9      # filter resistor (ohm) and capacitor (F)
V = 3.3                # logic high level, V
T_w = 20e-6            # pulse width, s
V_th = 0.7 * V         # CMOS input threshold for a high level, V
# END given

# BEGIN solve
tau = R * C
f = lambda t, v, u: (u - v) / tau
cross = lambda t, v, u: v[0] - V_th
cross.direction = 1
opts = dict(method="RK45", rtol=1e-10, atol=1e-12)
# integrate in two pieces: the input jumps at t = T_w
s1 = solve_ivp(f, (0, T_w), [0.0], args=(V,), events=cross, **opts)
s2 = solve_ivp(f, (T_w, 3 * T_w), [s1.y[0, -1]], args=(0.0,), **opts)
peak = s1.y[0, -1]
t_th = s1.t_events[0][0]
v_end = s2.y[0, -1]
peak_exact = V * (1 - np.exp(-T_w / tau))
t_th_exact = tau * np.log(V / (V - V_th))
v_end_exact = peak_exact * np.exp(-2 * T_w / tau)
f_c = 1 / (2 * np.pi * tau)
# a short glitch, 1 us at t = 50 us, in a 200 us run with the adaptive solver
# of Chapter 2: once in one piece, once split at the two edges of the pulse
t_g, w_g, t_run, tol = 50e-6, 1e-6, 200e-6, 1e-6
u_g = lambda t: V if t_g <= t < t_g + w_g else 0.0
ts, ys, nf_one, _ = dp45(lambda t, y: (u_g(t) - y) / tau, t_run, [0.0], tol, tol)
miss = np.max(np.abs(ys))
_, yb, nfb, _ = dp45(lambda t, y: (V - y) / tau, w_g, [0.0], tol, tol)   # during the pulse
glitch = yb[-1][0]                       # starts from rest: before the pulse v = 0
glitch_exact = V * (1 - np.exp(-w_g / tau))
# END solve

put("ch03.rc.R", R, unit=r"\kilo\ohm", scale=1e3, digits=2)
put("ch03.rc.C", C, unit=r"\nano\farad", scale=1e-9, digits=2)
put("ch03.rc.tau", tau, unit=r"\micro\second", scale=1e-6, digits=3)
put("ch03.rc.V", V, unit=r"\volt", digits=2)
put("ch03.rc.Tw", T_w, unit=r"\micro\second", scale=1e-6, digits=2)
put("ch03.rc.Vth", V_th, unit=r"\volt", digits=3)
put("ch03.rc.fc", f_c, unit=r"\kilo\hertz", scale=1e3, digits=3)
put("ch03.rc.peak", peak, unit=r"\volt", digits=4, rtol=1e-8)
put("ch03.rc.tth", t_th, unit=r"\micro\second", scale=1e-6, digits=4, rtol=1e-8)
put("ch03.rc.vend", v_end, unit=r"\milli\volt", scale=1e-3, digits=3, rtol=1e-6)
put("ch03.rc.errpeak", abs(peak - peak_exact) / peak_exact, digits=1, bound=1e-10)
put("ch03.rc.errtth", abs(t_th - t_th_exact) / t_th_exact, digits=1, bound=1e-10)
put("ch03.rc.wg", w_g, unit=r"\micro\second", scale=1e-6, digits=1)
put("ch03.rc.tg", t_g, unit=r"\micro\second", scale=1e-6, digits=2)
put("ch03.rc.trun", t_run, unit=r"\micro\second", scale=1e-6, digits=3)
put("ch03.rc.miss", miss, unit=r"\volt", digits=1, atol=1e-12)
put("ch03.rc.nfmiss", nf_one, fixed=0)
put("ch03.rc.glitch", glitch, unit=r"\milli\volt", scale=1e-3, digits=3, rtol=1e-7)
check(miss == 0.0 and abs(glitch - glitch_exact) < 1e-6,
      "ch03_wp1_rc_pulse: miss == 0.0 and abs(glitch - glitch_exact) < 1e-6")
check(abs(peak - peak_exact) < 1e-8 and abs(t_th - t_th_exact) < 1e-12,
      "ch03_wp1_rc_pulse: abs(peak - peak_exact) < 1e-8 and abs(t_th - t_th_exact) < 1e-12")
