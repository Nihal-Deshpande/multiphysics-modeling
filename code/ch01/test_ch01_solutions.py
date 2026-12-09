"""Tests for the Chapter 1 exercises: run ``python -m pytest`` in code/ch01."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import numpy as np
import pytest
from ch01_solutions import tau_rc, fraction_left, bisect, number_of_groups, energy_balance
from first_order import first_order_response, time_to_reach


# BEGIN tests
def test_tau_rc_value():
    assert tau_rc(4.7e3, 2.2e-6) == pytest.approx(10.34e-3, rel=1e-12)


def test_tau_rc_rejects_bad_input():
    with pytest.raises(ValueError):
        tau_rc(-1.0, 1e-6)


def test_fraction_left_known_points():
    assert fraction_left(0) == 1.0
    assert fraction_left(1) == pytest.approx(np.exp(-1))


def test_fraction_left_decreases():           # a property, checked on many inputs
    n = np.sort(np.random.default_rng(1).uniform(0, 20, 1000))
    assert np.all(np.diff(fraction_left(n)) <= 0)


def test_bisection_agrees_with_formula():
    tau, V_s, V_t = 0.47, 12.0, 9.0
    t_num = bisect(lambda t: first_order_response(t, 0.0, V_s, tau) - V_t, 0.0, 10.0)
    assert t_num == pytest.approx(time_to_reach(V_t, 0.0, V_s, tau), rel=1e-9)


def test_pi_groups_photoconductor():
    #        dn   g   tau  t      (columns), rows L M T I Th N
    D = [[-3, -3, 0, 0], [0, 0, 0, 0], [0, -1, 1, 1],
         [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert number_of_groups(D) == 2


def test_balance_catches_missing_flow():      # a test that the test can fail
    R, C, V_s = 10e3, 100e-9, 5.0
    t = np.linspace(0, 20 * R * C, 20001)
    v = V_s * (1 - np.exp(-t / (R * C)))
    assert abs(energy_balance(t, v, R, C, V_s)) < 1e-6
    assert abs(energy_balance(t, v, R, C, V_s, include_resistor=False)) > 0.4
# END tests


from ch01_solutions import maclaurin_exp, diode_small_signal, radiation_equals_convection


def test_maclaurin_error_scales_as_next_power():
    for n in (1, 2, 3):
        e1 = abs(maclaurin_exp(0.01, n) - np.exp(0.01))
        e2 = abs(maclaurin_exp(0.005, n) - np.exp(0.005))
        assert abs(np.log2(e1 / e2) - (n + 1)) < 0.05


def test_diode_small_signal_limit():
    exact, linear = diode_small_signal(1e-3, np.array([1e-4, 5e-3]))
    rel = np.abs(linear / exact - 1)
    assert rel[0] < 0.01 and rel[1] > 0.05


def test_radiation_equals_convection():
    T = radiation_equals_convection(10.0, 0.95, 294.15)
    sigma = 5.670374419e-8
    assert abs(0.95 * sigma * (T**4 - 294.15**4) / (10.0 * (T - 294.15)) - 1) < 1e-9
    assert T > 294.15


from ch01_solutions import compound_fraction, cf_pi, cf_below, heat_peak, box_centre


def test_compound_fraction_tends_to_inverse_e():
    n = np.array([100, 1000, 10000])
    err = np.exp(-1) - compound_fraction(n)
    assert np.all(err > 0) and np.allclose(err * n, np.exp(-1) / 2, rtol=0.02)


def test_cf_plus_pi_solves_the_equation():
    tau, K, u, y0 = 1e-3, 1.0, 5.0, 0.0
    y = lambda t: sum(cf_pi(t, tau, K, u, y0))
    t, dt = 0.7e-3, 1e-8
    dy = (y(t + dt) - y(t - dt)) / (2 * dt)
    assert abs(tau * dy + y(t) - K * u) < 1e-6 * K * u
    cf = lambda t: cf_pi(t, tau, K, u, y0)[0]
    assert abs(tau * (cf(t + dt) - cf(t - dt)) / (2 * dt) + cf(t)) < 1e-6 * K * u
    # a different start changes only the CF
    assert np.isclose(cf_pi(t, tau, K, u, 2.0)[1], cf_pi(t, tau, K, u, y0)[1])


def test_cf_below_is_the_99_percent_time():
    t = cf_below(1e-3, 1.0, 5.0, 0.0, 0.01)
    cf, pi_ = cf_pi(t, 1e-3, 1.0, 5.0, 0.0)
    assert np.isclose(abs(cf), 0.01 * abs(pi_))
    assert np.isclose(t / 1e-3, np.log(100))


def test_heat_peak_satisfies_the_heat_equation():
    D, s0 = 8.9e-5, 1e-3
    x, t, dx, dt = 0.4e-3, 5e-3, 1e-6, 1e-6
    u = lambda x, t: heat_peak(x, t, s0, D, 50.0)
    ut = (u(x, t + dt) - u(x, t - dt)) / (2 * dt)
    uxx = (u(x + dx, t) - 2 * u(x, t) + u(x - dx, t)) / dx**2
    assert abs(ut - D * uxx) < 1e-4 * abs(ut)


def test_box_centre_converges_to_a_quarter_of_the_lid():
    assert abs(box_centre(50) - 25.0) < 1e-9


from ch01_solutions import terminal_current


def test_terminal_current_dark_value_and_linearity():
    p = dict(N_A=1e21, mu_n=0.14, mu_p=0.045, ell=5e-3, w=1e-3, H=1e-4, V_b=2.5)
    I_0 = terminal_current(0.0, **p)
    # dark current worked out by hand: e mu_p N_A w H V_b / ell
    assert np.isclose(I_0, 1.602176634e-19 * 0.045 * 1e21 * 1e-3 * 1e-4 * 2.5 / 5e-3, rtol=1e-12)
    dn = 1e19
    assert np.isclose(terminal_current(2 * dn, **p) - I_0,
                      2 * (terminal_current(dn, **p) - I_0), rtol=1e-12)
