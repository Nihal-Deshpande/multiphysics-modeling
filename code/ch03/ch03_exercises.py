"""Chapter 3 exercises -- givens and answers (answers go to the answers appendix)."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "common"))
sys.path.insert(0, str(here.parent / "ch02"))
sys.path.insert(0, str(here))
import numpy as np
from scipy.integrate import solve_ivp
from bookio import check, put
from odesolvers import dp45
from ch03_solutions import (step_response, rise_time, f_max_logic, duhamel, biot,
                            fit_tau, three_point_tau, bulk_and_surface, sphere_roots,
                            pi_poly, impulse_train, exp_input_peak, sift,
                            no_transient_phase)


# 3.1 RL circuit switched onto a battery
L1, R1, V1, t1 = 10e-3, 50.0, 12.0, 0.5e-3
tau1 = L1 / R1
i1 = step_response(t1, tau1, 1 / R1, V1)
put("ch03.ex.L1", L1, unit=r"\milli\henry", scale=1e-3, digits=2)
put("ch03.ex.R1", R1, unit=r"\ohm", digits=2)
put("ch03.ex.V1", V1, unit=r"\volt", digits=2)
put("ch03.ex.t1", t1, unit=r"\milli\second", scale=1e-3, digits=1)
put("ch03.ex.tau1", tau1, unit=r"\milli\second", scale=1e-3, digits=2)
put("ch03.ex.i1", i1, unit=r"\milli\ampere", scale=1e-3, digits=3)

# 3.2 rise time from a sampled record
tau2, dt2 = 1e-6, 50e-9
t2 = np.arange(0, 10e-6 + dt2 / 2, dt2)
tr2 = rise_time(t2, 1 - np.exp(-t2 / tau2), 1.0)
put("ch03.ex.tau2", tau2, unit=r"\micro\second", scale=1e-6, digits=1)
put("ch03.ex.dt2", dt2, unit=r"\nano\second", scale=1e-9, digits=2)
put("ch03.ex.tr2", tr2, unit=r"\micro\second", scale=1e-6, digits=4, rtol=1e-9)
put("ch03.ex.err2", (tr2 / (tau2 * np.log(9)) - 1) * 100, unit=r"\percent", digits=2, rtol=1e-6)

# 3.3 settling of a thermocouple to 0.5 %
tau3, p3 = 0.8, 0.5                               # s; settling band in per cent
put("ch03.ex.tau3", tau3, unit=r"\second", digits=1)
put("ch03.ex.p3", p3, unit=r"\percent", digits=1)
put("ch03.ex.ts3", tau3 * np.log(100 / p3), unit=r"\second", digits=3)

# 3.4 fastest square wave through the filter of Worked Problem 3.1
V4 = 3.3
put("ch03.ex.V4", V4, unit=r"\volt", digits=2)
f4 = f_max_logic(10e-6, V4)
put("ch03.ex.f4", f4, unit=r"\kilo\hertz", scale=1e3, digits=3)

# 3.5 half-sine pulse of length tau through tau dy/dt + y = u
t5 = np.linspace(0, 3.0, 3001)
u5 = np.where(t5 <= 1.0, np.sin(np.pi * t5), 0.0)
y5 = duhamel(u5, t5, 1.0)
put("ch03.ex.peak5", y5.max(), digits=4, rtol=1e-8)
put("ch03.ex.tpeak5", t5[np.argmax(y5)], digits=3)

# 3.6 three Biot numbers
d6a, h6a, d6b, h6b, d6c, h6c = 1e-3, 20.0, 6e-3, 50.0, 50e-3, 200.0
put("ch03.ex.d6a", d6a, unit=r"\milli\metre", scale=1e-3, digits=1)
put("ch03.ex.h6a", h6a, digits=2)
put("ch03.ex.d6b", d6b, unit=r"\milli\metre", scale=1e-3, digits=1)
put("ch03.ex.h6b", h6b, digits=2)
put("ch03.ex.d6c", d6c, unit=r"\milli\metre", scale=1e-3, digits=2)
put("ch03.ex.h6c", h6c, digits=3)
put("ch03.ex.Bi6a", biot("cylinder", d6a, h6a, 401.0), digits=2)
put("ch03.ex.Bi6b", biot("plate", d6b, h6b, 1.4), digits=3)
put("ch03.ex.Bi6c", biot("cylinder", d6c, h6c, 14.9), digits=3)

# 3.7 fifty balls of Worked Problem 3.4 into 0.5 L of the same oil at 40 degC
N7, d7, rho7, h7 = 50, 10e-3, 7832.0, 500.0
# steel c_p at the mean temperature of the cooling, as in Worked Problem 3.4
c7 = np.interp((300.0 + 100.0) / 2 + 273.15, [300.0, 400.0, 600.0], [434.0, 487.0, 559.0])
rho_oil, c_oil, V_oil = 876.0, 1964.0, 0.5e-3     # engine oil at 40 C (Cengel & Ghajar 2015, Table A-13; Appendix B): kg/m^3, J/(kg K), m^3
Cb = N7 * rho7 * c7 * np.pi * d7**3 / 6           # J/K, all balls
Cw = rho_oil * c_oil * V_oil                      # J/K, oil
hA = N7 * h7 * np.pi * d7**2                      # W/K
Tb0, Tw0, Tev7 = 300.0, 40.0, 100.0
Tf7 = (Cb * Tb0 + Cw * Tw0) / (Cb + Cw)
f7 = lambda t, T: [-hA * (T[0] - T[1]) / Cb, hA * (T[0] - T[1]) / Cw]
ev7 = lambda t, T: T[0] - Tev7
ev7.terminal, ev7.direction = True, -1
s7 = solve_ivp(f7, (0, 200), [Tb0, Tw0], events=ev7, rtol=1e-10, atol=1e-10)
t7 = s7.t_events[0][0]
lam7 = hA / Cb + hA / Cw                          # the non-zero eigenvalue is -lam7
t7exact = np.log((Tb0 - Tf7) / (Tev7 - Tf7)) / lam7
check(abs(t7 - t7exact) < 1e-7 * t7exact and Tf7 < Tev7 - 20,
      "ch03_exercises: abs(t7 - t7exact) < 1e-7 * t7exact and Tf7 < Tev7 - 20")
put("ch03.ex.N7", N7, fixed=0)
put("ch03.ex.V7", V_oil, unit=r"\litre", scale=1e-3, digits=1)
put("ch03.ex.Tw7", Tw0, unit=r"\degreeCelsius", digits=2)
put("ch03.ex.Tev7", Tev7, unit=r"\degreeCelsius", digits=3)
put("ch03.ex.rho7", rho_oil, unit=r"\kilo\gram\per\cubic\metre", digits=3)
put("ch03.ex.c7", c_oil, unit=r"\joule\per\kilo\gram\per\kelvin", digits=4)
put("ch03.ex.Tf7", Tf7, unit=r"\degreeCelsius", digits=3)
put("ch03.ex.t7", t7, unit=r"\second", digits=3, rtol=1e-7)
put("ch03.ex.lam7", 1 / lam7, unit=r"\second", digits=3)
tau7 = rho7 * c7 * (d7 / 6) / h7                 # one ball in an infinite bath
put("ch03.ex.t7inf", tau7 * np.log((Tb0 - Tw0) / (Tev7 - Tw0)), unit=r"\second", digits=3)

# 3.8 the lifetime fit of Worked Problem 3.3 with a 5 LSB threshold
lsb = 1.1 / 2**10
t8 = np.arange(201) * 1e-6
v8 = np.floor(np.exp(-t8 / 20e-6) / lsb + 0.5) * lsb
thr8 = 5
tau8 = fit_tau(t8, v8, thr8 * lsb)
put("ch03.ex.thr8", thr8, fixed=0)
put("ch03.ex.tau8", tau8, unit=r"\micro\second", scale=1e-6, digits=4, rtol=1e-8)

# 3.9 three readings of a cooling probe
y9, dt9 = (80.0, 52.0, 37.0), 10.0
tau9, Tinf9 = three_point_tau(*y9, dt9)
for k_, v_ in zip("abc", y9):
    put(f"ch03.ex.y9{k_}", v_, unit=r"\degreeCelsius", digits=3)
put("ch03.ex.dt9", dt9, unit=r"\second", digits=2)
# an independent check that needs no code: 80, 50, 35 degC at 10 s give
# tau = 10 s / ln 2 and a room temperature of exactly 20 degC
yk9 = (80.0, 50.0, 35.0)
tauk9, Tk9 = three_point_tau(*yk9, dt9)
check(abs(tauk9 - dt9 / np.log(2)) < 1e-12 and abs(Tk9 - 20.0) < 1e-12,
      "ch03_exercises: abs(tauk9 - dt9 / np.log(2)) < 1e-12 and abs(Tk9 - 20.0) < 1e-12")
for k_, v_ in zip("abc", yk9):
    put(f"ch03.ex.yk9{k_}", v_, unit=r"\degreeCelsius", digits=2)
put("ch03.ex.Tk9", Tk9, unit=r"\degreeCelsius", digits=2)
put("ch03.ex.tau9", tau9, unit=r"\second", digits=3)
put("ch03.ex.Tinf9", Tinf9, unit=r"\degreeCelsius", digits=3)

# 3.10 the book's Dormand-Prince solver at two tolerances on a step response
for tol, key in ((1e-3, "a"), (1e-6, "b")):
    ts, ys, nf, rej = dp45(lambda t, y: 1.0 - y, 5.0, [0.0], tol, tol)
    err = np.max(np.abs(np.array(ys)[:, 0] - (1 - np.exp(-np.array(ts)))))
    put(f"ch03.ex.err10{key}", err, digits=2, rtol=1e-6)
    put(f"ch03.ex.nf10{key}", nf, fixed=0)

# 3.11 a thin copper wire as a fuse: (a) constant resistivity, (b) linearised
d11, I11, h11, T11, Tm = 0.2e-3, 10.0, 50.0, 25.0, 1085.0
rho20, alpha20 = 1.7241e-8, 3.93e-3               # annealed Cu at 20 degC (IEC 60028)
A11 = np.pi * d11**2 / 4
P11 = I11**2 * rho20 / A11                        # W per metre of wire
dT11 = P11 / (h11 * np.pi * d11)
tau11 = 8933.0 * 385.0 * (d11 / 4) / h11
f11 = lambda t, T: (T11 + dT11 - T) / tau11
ev11 = lambda t, T: T[0] - Tm
ev11.terminal, ev11.direction = True, 1
s11 = solve_ivp(f11, (0, 10 * tau11), [T11], events=ev11, rtol=1e-10, atol=1e-10)
t11 = s11.t_events[0][0]
check(abs(t11 - tau11 * np.log(dT11 / (dT11 - (Tm - T11)))) < 1e-7 * t11,
      "ch03_exercises: abs(t11 - tau11 * np.log(dT11 / (dT11 - (Tm - T11)))) < 1e-7 * t11")
put("ch03.ex.dT11", dT11, unit=r"\kelvin", digits=3)
put("ch03.ex.tau11", tau11, unit=r"\second", digits=3)
put("ch03.ex.t11", t11, unit=r"\second", digits=3, rtol=1e-7)
put("ch03.ex.d11", d11, unit=r"\milli\metre", scale=1e-3, digits=1)
put("ch03.ex.I11", I11, unit=r"\ampere", digits=2)
put("ch03.ex.h11", h11, unit=r"\watt\per\square\metre\per\kelvin", digits=2)
put("ch03.ex.Ta11", T11, unit=r"\degreeCelsius", digits=2)
put("ch03.ex.Tm11", Tm, unit=r"\degreeCelsius", digits=4)
put("ch03.ex.alpha11", alpha20, unit=r"\per\kelvin", digits=3)
# (b) rho(T) = rho20 [1 + alpha20 (T - 20 degC)]: the balance stays linear,
# C' dT/dt = (I^2 rho20 alpha20 / A - h pi d) T + const, with eigenvalue
C11 = 8933.0 * 385.0 * A11                        # heat capacity per metre, J/(m K)
gain11 = I11**2 * rho20 * alpha20 / A11           # extra heating per kelvin, W/(m K)
loss11 = h11 * np.pi * d11                        # convective loss per kelvin, W/(m K)
lam11 = (gain11 - loss11) / C11                   # > 0: no steady state, runaway
Ic11 = np.sqrt(loss11 * A11 / (rho20 * alpha20))  # current at which lam11 = 0
fb11 = lambda t, T: (I11**2 * rho20 * (1 + alpha20 * (T - 20.0)) / A11
                     - loss11 * (T - T11)) / C11
evb11 = lambda t, T: T[0] - Tm
evb11.terminal, evb11.direction = True, 1
sb11 = solve_ivp(fb11, (0, 10 * tau11), [T11], events=evb11, rtol=1e-10, atol=1e-10)
tb11 = sb11.t_events[0][0]
check(lam11 > 0 and Ic11 < I11 and tb11 < t11,
      "ch03_exercises: lam11 > 0 and Ic11 < I11 and tb11 < t11")
put("ch03.ex.gain11", gain11, unit=r"\watt\per\metre\per\kelvin", digits=3)
put("ch03.ex.loss11", loss11, unit=r"\watt\per\metre\per\kelvin", digits=3)
put("ch03.ex.lam11", lam11, unit=r"\per\second", digits=3)
put("ch03.ex.Ic11", Ic11, unit=r"\ampere", digits=3)
# the only equilibrium of the linearised model: heating = loss
Teq11 = (I11**2 * rho20 * (1 - 20.0 * alpha20) / A11 + loss11 * T11) / (loss11 - gain11)
check(Teq11 < -273.15,
      "ch03_exercises: Teq11 < -273.15")
put("ch03.ex.Teq11", Teq11, unit=r"\degreeCelsius", digits=4)
put("ch03.ex.tb11", tb11, unit=r"\second", digits=3, rtol=1e-7)

# 3.12 lag compensation for the thermistor of Worked Problem 3.6
tau12, rate12 = 2225.0 * 835.0 * (1e-3 / 6) / 100.0, 2.0
t12 = np.arange(0, 120.0 + 0.25, 0.5)
oven = 25.0 + rate12 * np.minimum(t12, 60.0)
Ts = np.where(t12 <= 60, oven - rate12 * tau12 * (1 - np.exp(-t12 / tau12)),
              145.0 - rate12 * tau12 * (1 - np.exp(-60 / tau12)) * np.exp(-(t12 - 60) / tau12))
est = Ts[1:-1] + tau12 * (Ts[2:] - Ts[:-2]) / 1.0      # central difference, 2 dt = 1 s
tm = t12[1:-1]
ramp = (tm >= 5 * tau12) & (tm <= 59.5)
put("ch03.ex.err12", np.max(np.abs(est[ramp] - oven[1:-1][ramp])), unit=r"\kelvin",
    digits=2, rtol=1e-6)
dt12 = 0.5
err_all = est - oven[1:-1]
k12 = np.argmax(np.abs(err_all))                  # largest error, with its sign
put("ch03.ex.dt12", dt12, unit=r"\second", digits=1)
put("ch03.ex.big12", err_all[k12], unit=r"\kelvin", digits=3, rtol=1e-8)
put("ch03.ex.tbig12", tm[k12], unit=r"\second", digits=3)
put("ch03.ex.over12", np.max(err_all), unit=r"\kelvin", digits=3, rtol=1e-8)
put("ch03.ex.tover12", tm[np.argmax(err_all)], unit=r"\second", digits=3)
# a jump J = -rate/tau in the second derivative of the reading gives a
# central-difference error of tau * dt * J / 4 at the corner sample
put("ch03.ex.pred12", -tau12 * dt12 * (rate12 / tau12) / 4, unit=r"\kelvin", digits=3)
check(tm[k12] == 60.0 and err_all[k12] < 0,
      "ch03_exercises: tm[k12] == 60.0 and err_all[k12] < 0")

# 3.13 load resistor for a 10 MHz photodiode front end
f13 = 10e6
put("ch03.ex.f13", f13, unit=r"\mega\hertz", scale=1e6, digits=2)
RL13 = 1 / (2 * np.pi * f13 * 10e-12)
put("ch03.ex.RL13", RL13, unit=r"\kilo\ohm", scale=1e3, digits=3)
put("ch03.ex.V13", 50e-6 * RL13, unit=r"\milli\volt", scale=1e-3, digits=3)

# 3.14 Biot number at which the lumped model is 5 % optimistic for a sphere
def ratio14(Bi, theta=0.3):
    z = sphere_roots(Bi, 40)
    Cn = 4 * (np.sin(z) - z * np.cos(z)) / (2 * z - np.sin(2 * z))
    a, b = 0.0, 100.0 / Bi
    for _ in range(200):
        m = (a + b) / 2
        if np.sum(Cn * np.exp(-z**2 * m)) > theta:
            a = m
        else:
            b = m
    return ((a + b) / 2) / (np.log(1 / theta) / (3 * Bi))
lo, hi = 0.01, 1.0
for _ in range(100):
    m = (lo + hi) / 2
    if ratio14(m) - 1 < 0.05:
        lo = m
    else:
        hi = m
Bi14 = (lo + hi) / 2
put("ch03.ex.Bi14", Bi14, digits=3, rtol=1e-7)
put("ch03.ex.Bil14", Bi14 / 3, digits=3, rtol=1e-7)

# 3.15 bulk lifetime and surface recombination from two wafers
tb15, S15 = bulk_and_surface(200e-6, 50e-6, 500e-6, 80e-6)
put("ch03.ex.tb15", tb15, unit=r"\micro\second", scale=1e-6, digits=3)
put("ch03.ex.S15", S15, unit=r"\centi\metre\per\second", scale=1e-2, digits=3)
put("ch03.ex.Wa15", 200e-6, unit=r"\micro\metre", scale=1e-6, digits=3)
put("ch03.ex.Wb15", 500e-6, unit=r"\micro\metre", scale=1e-6, digits=3)
put("ch03.ex.ta15", 50e-6, unit=r"\micro\second", scale=1e-6, digits=2)
put("ch03.ex.tbb15", 80e-6, unit=r"\micro\second", scale=1e-6, digits=2)
D15 = 1400e-4 * 0.025852                          # D_n of Worked Problem 3.7, m^2/s
put("ch03.ex.Bis15", S15 * 500e-6 / (2 * D15), digits=2)
# independent check: tau_b = 100 us and S = 1 m/s give tau_eff = 50 us at 200 um
tk15 = 1 / (1 / 100e-6 + 2 * 1.0 / 200e-6)
check(abs(tk15 - 50e-6) < 1e-15,
      "ch03_exercises: abs(tk15 - 50e-6) < 1e-15")
put("ch03.ex.tbk15", 100e-6, unit=r"\micro\second", scale=1e-6, digits=3)
put("ch03.ex.Sk15", 1.0, unit=r"\metre\per\second", digits=1)
put("ch03.ex.tk15", tk15, unit=r"\micro\second", scale=1e-6, digits=2)

# 3.16 a relay coil with a freewheel diode
L16, R16, V16, Ion, Ioff, Vd = 0.1, 200.0, 24.0, 80e-3, 30e-3, 0.7
tau16, Iss = L16 / R16, V16 / R16
for k_, v_, u_, sc_, dg_ in (("L16", L16, r"\henry", 1, 1), ("R16", R16, r"\ohm", 1, 3),
                             ("V16", V16, r"\volt", 1, 2), ("Ion16", Ion, r"\milli\ampere", 1e-3, 2),
                             ("Ioff16", Ioff, r"\milli\ampere", 1e-3, 2), ("Vd16", Vd, r"\volt", 1, 1)):
    put(f"ch03.ex.{k_}", v_, unit=u_, scale=sc_, digits=dg_)
put("ch03.ex.tau16", tau16, unit=r"\milli\second", scale=1e-3, digits=2)
put("ch03.ex.on16", tau16 * np.log(Iss / (Iss - Ion)), unit=r"\milli\second",
    scale=1e-3, digits=3)
put("ch03.ex.off16", tau16 * np.log((Iss + Vd / R16) / (Ioff + Vd / R16)),
    unit=r"\milli\second", scale=1e-3, digits=3)

# 3.17 the filter of Worked Problem 3.1 starts at 1.2 V when the step arrives
tau17, V17, Vth17, y017 = 10e-6, 3.3, 0.7 * 3.3, 1.2
put("ch03.ex.y17", y017, unit=r"\volt", digits=2)
put("ch03.ex.t17", tau17 * np.log((V17 - y017) / (V17 - Vth17)), unit=r"\micro\second",
    scale=1e-6, digits=3)

# 3.18 final-value problem: reading 60.0 degC at 5 s in a 20 degC bath
tau18 = 2225.0 * 835.0 * (1e-3 / 6) / 100.0
T18, t18, Ta18, u18 = 60.0, 5.0, 20.0, 0.1       # reading, its time, still air, reading error
put("ch03.ex.T18r", T18, unit=r"\degreeCelsius", digits=3)
put("ch03.ex.t18", t18, unit=r"\second", digits=1)
put("ch03.ex.Ta18", Ta18, unit=r"\degreeCelsius", digits=2)
put("ch03.ex.u18", u18, unit=r"\kelvin", digits=1)
put("ch03.ex.T18", Ta18 + (T18 - Ta18) * np.exp(t18 / tau18), unit=r"\degreeCelsius", digits=3)
put("ch03.ex.dT18", u18 * np.exp(t18 / tau18), unit=r"\kelvin", digits=2)
put("ch03.ex.g18", np.exp(t18 / tau18), digits=3)
ut18 = 0.10                                      # relative standard uncertainty of tau (calibration)
T0 = lambda ta: Ta18 + (T18 - Ta18) * np.exp(t18 / ta)
put("ch03.ex.ut18", ut18 * 100, unit=r"\percent", digits=2)
put("ch03.ex.T18two", T0(tau18), unit=r"\degreeCelsius", digits=2)
put("ch03.ex.tau18", tau18, unit=r"\second", digits=2)
put("ch03.ex.dTt18", (T0(tau18 * (1 - ut18)) - T0(tau18 * (1 + ut18))) / 2, unit=r"\kelvin", digits=2)

# 3.19 narrowest unit-area pulse whose peak is within 5 % of the impulse response
lo, hi = 1e-6, 1.0
for _ in range(200):
    m = (lo + hi) / 2
    lo, hi = (m, hi) if (1 - np.exp(-m)) / m > 0.95 else (lo, m)
put("ch03.ex.w19", (lo + hi) / 2, digits=3, rtol=1e-8)

# 3.20 flux ratio of a 100 um region (L of Worked Problem 3.7): insulated and ohmic back
L20 = np.sqrt(1400e-4 * 0.025852 * 10e-6)
W20 = 100e-6
put("ch03.ex.W20", W20, unit=r"\micro\metre", scale=1e-6, digits=3)
w20 = W20 / L20
put("ch03.ex.rins20", np.tanh(w20), digits=3)
put("ch03.ex.rohm20", 1 / np.tanh(w20), digits=3)


# 3.21 oven programme 20 + 2t + 0.01t^2 (degC, t in min) read by a sensor of tau = 0.5 min
a21, tau21, t21 = [20.0, 2.0, 0.01], 0.5, 30.0
c21 = pi_poly(a21, tau21)
lag21 = np.polyval(a21[::-1], t21) - np.polyval(c21[::-1], t21)
put("ch03.ex.lag21", lag21, unit=r"\kelvin", digits=4)
put("ch03.ex.tau21", tau21, unit=r"\minute", digits=1)
put("ch03.ex.t21", t21, unit=r"\minute", digits=2)

# 3.22 two 2 nC packets into R = 10 kohm, C = 100 pF holding 1.0 V, at 0 and 0.5 us
R22, C22, Q22, y022, t22 = 10e3, 100e-12, 2e-9, 1.0, 0.5e-6
tau22, J22 = R22 * C22, Q22 / C22
v22 = impulse_train(y022, tau22, [J22, J22], [0.0, t22], t22)
put("ch03.ex.v22", v22, unit=r"\volt", digits=3)
put("ch03.ex.C22", C22, unit=r"\pico\farad", scale=1e-12, digits=3)
put("ch03.ex.R22", R22, unit=r"\kilo\ohm", scale=1e3, digits=2)
put("ch03.ex.Q22", Q22, unit=r"\nano\coulomb", scale=1e-9, digits=1)
put("ch03.ex.y22", y022, unit=r"\volt", digits=2)
put("ch03.ex.ts22", t22, unit=r"\micro\second", scale=1e-6, digits=1)
put("ch03.ex.Vl22", 5.0, unit=r"\volt", digits=1)
put("ch03.ex.t22", t22 + tau22 * np.log(v22 / 5.0), unit=r"\micro\second", scale=1e-6, digits=3)

# 3.23 body with tau = 20 s, K = 0.1 K/W, fed P = 50 W e^{-t/5 s}
K23, P23, tau23, tu23 = 0.1, 50.0, 20.0, 5.0
tpk23, ypk23 = exp_input_peak(K23, P23, tau23, tu23)
put("ch03.ex.tau23", tau23, unit=r"\second", digits=2)
put("ch03.ex.K23", K23, unit=r"\kelvin\per\watt", digits=1)
put("ch03.ex.P23", P23, unit=r"\watt", digits=2)
put("ch03.ex.tu23", tu23, unit=r"\second", digits=1)
put("ch03.ex.tpk23", tpk23, unit=r"\second", digits=3)
put("ch03.ex.ypk23", ypk23, unit=r"\kelvin", digits=3)
put("ch03.ex.yimp23", K23 * P23 * tu23 / tau23, unit=r"\kelvin", digits=3)

# 3.24 observed orders of the sifting error, f = exp, a = 0
orders = {}
for sh in ("rect", "gauss"):
    e1, e2 = abs(sift(np.exp, 0, 0.1, sh) - 1), abs(sift(np.exp, 0, 0.05, sh) - 1)
    orders[sh] = np.log2(e1 / e2)
put("ch03.ex.ord24r", orders["rect"], digits=3, rtol=1e-6)
put("ch03.ex.ord24g", orders["gauss"], digits=3, rtol=1e-6)

# 3.25 switch-on phase without a transient, 50 Hz into tau = 5 ms
put("ch03.ex.f25", 50.0, unit=r"\hertz", digits=2)
put("ch03.ex.tau25", 5e-3, unit=r"\milli\second", scale=1e-3, digits=1)
put("ch03.ex.phi25", np.degrees(no_transient_phase(2 * np.pi * 50, 5e-3)),
    unit=r"\degree", digits=3)
