"""Tests for the Chapter 3 exercises: run ``python -m pytest`` in code/ch03."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from ch03_solutions import (step_response, rise_time, square_wave_extremes,
                            f_max_logic, duhamel, char_length, biot, fit_tau,
                            three_point_tau, bulk_and_surface)


# BEGIN tests
def test_step_response_satisfies_the_ode():
    tau, K, u, y0 = 0.2e-3, 0.5, 12.0, 1.0
    t = np.linspace(0, 5 * tau, 2001)
    y = step_response(t, tau, K, u, y0)
    resid = tau * np.gradient(y, t) + y - K * u
    assert y[0] == y0 and np.max(np.abs(resid[1:-1])) < 1e-5


def test_rise_time_of_an_exponential_is_tau_ln9():
    t = np.linspace(0, 10, 20001)
    assert abs(rise_time(t, 1 - np.exp(-t), 1.0) - np.log(9)) < 1e-6


def test_square_wave_against_simulation():
    tau, V, T = 1.0, 1.0, 1.5
    f = lambda t, v: ((V if (t % T) < T / 2 else 0.0) - v) / tau
    v = [0.0]
    for k in range(40):                         # integrate period by period
        for a, b in ((k * T, k * T + T / 2), (k * T + T / 2, (k + 1) * T)):
            s = solve_ivp(f, (a, b), v, rtol=1e-10, atol=1e-12,
                          t_eval=[b], first_step=1e-6)
            v = s.y[:, -1]
            if b == k * T + T / 2:
                vmax = v[0]
    assert np.allclose([vmax, v[0]], square_wave_extremes(T, tau, V), atol=1e-8)


def test_f_max_meets_both_thresholds():
    tau, V = 10e-6, 3.3
    vmax, vmin = square_wave_extremes(1 / f_max_logic(tau, V), tau, V)
    assert np.isclose(vmax, 0.7 * V) and vmin <= 0.3 * V + 1e-12


@pytest.mark.parametrize("n", [200, 400])
def test_duhamel_matches_step_and_is_second_order(n):
    t = np.linspace(0, 5, n + 1)
    e = np.max(np.abs(duhamel(np.ones_like(t), t, 1.0) - (1 - np.exp(-t))))
    t2 = np.linspace(0, 5, 2 * n + 1)
    e2 = np.max(np.abs(duhamel(np.ones_like(t2), t2, 1.0) - (1 - np.exp(-t2))))
    assert e < 1e-4 and 3.8 < e / e2 < 4.2


def test_char_length_is_volume_over_area():
    d = 0.02
    assert np.isclose(char_length("sphere", d), (np.pi * d**3 / 6) / (np.pi * d**2))
    assert np.isclose(char_length("cylinder", d), (np.pi * d**2 / 4) / (np.pi * d))
    assert np.isclose(biot("plate", 6e-3, 50.0, 1.4), 50 * 3e-3 / 1.4)


def test_fit_tau_recovers_a_clean_decay():
    t = np.linspace(0, 1e-4, 101)
    assert abs(fit_tau(t, 2.0 * np.exp(-t / 17e-6), 1e-6) / 17e-6 - 1) < 1e-10


def test_three_point_tau_round_trip():
    tau, y_inf, dt = 16.0, 19.7, 10.0
    y = y_inf + 60.0 * np.exp(-np.array([0, dt, 2 * dt]) / tau)
    assert np.allclose(three_point_tau(*y, dt), (tau, y_inf))


def test_bulk_and_surface_round_trip():
    tb, S = 133e-6, 1.25
    taus = [1 / (1 / tb + 2 * S / W) for W in (200e-6, 500e-6)]
    assert np.allclose(bulk_and_surface(200e-6, taus[0], 500e-6, taus[1]), (tb, S))
# END tests


@pytest.mark.parametrize("Bi, z1, C1", [(0.1, 0.5423, 1.0298), (0.4, 1.0528, 1.1164),
                                        (1.0, 1.5708, 1.2732)])
def test_sphere_roots_match_the_handbook_table(Bi, z1, C1):
    from ch03_solutions import sphere_roots
    z = sphere_roots(Bi, 3)
    C = 4 * (np.sin(z[0]) - z[0] * np.cos(z[0])) / (2 * z[0] - np.sin(2 * z[0]))
    assert abs(z[0] - z1) < 6e-5 and abs(C - C1) < 6e-5
    assert np.all(np.abs(1 - z * np.cos(z) / np.sin(z) - Bi) < 1e-9)


from ch03_solutions import bvp_direct, bvp_shoot


def _exact_end(W, L, D, S):
    w, s = W / L, S * L / D
    return 1 / (np.cosh(w) + s * np.sinh(w))


@pytest.mark.parametrize("S", [0.0, 5.0, 50.0])
def test_bvp_grid_and_shooting_agree_with_exact(S):
    L, D = 1e-4, 3e-3
    W = 2 * L
    x, dn = bvp_direct(W, L, D, S, 200)
    _, dn2 = bvp_direct(W, L, D, S, 400)
    e1, e2 = abs(dn[-1] - _exact_end(W, L, D, S)), abs(dn2[-1] - _exact_end(W, L, D, S))
    assert e1 < 1e-4 and 3.8 < e1 / e2 < 4.2
    assert abs(bvp_shoot(W, L, D, S) / _exact_end(W, L, D, S) - 1) < 1e-8


from ch03_solutions import pi_poly, impulse_train, exp_input_peak, sift, no_transient_phase


def test_pi_poly_satisfies_the_equation_and_the_table():
    rng = np.random.default_rng(3)
    for n in range(4):
        a, tau, K = rng.normal(size=n + 1), 0.7, 1.3
        c = pi_poly(a, tau, K)
        t = np.linspace(0, 3, 31)
        yp = np.polyval(c[::-1], t)
        dyp = np.polyval(np.polyder(c[::-1]), t) if n else 0 * t
        assert np.max(np.abs(tau * dyp + yp - K * np.polyval(a[::-1], t))) < 1e-12
    assert np.allclose(pi_poly([0, 0, 1], 2.0), [8.0, -4.0, 1.0])


def test_impulse_train_matches_solver_with_restarts():
    tau, y = 1e-6, [1.0]
    t_seg = [0, 0.5e-6, 3e-6]
    y_now = 1.0 + 20.0
    for a, b in zip(t_seg[:-1], t_seg[1:]):
        s = solve_ivp(lambda t, y: -y / tau, (a, b), [y_now], rtol=1e-12, atol=1e-12)
        y_now = s.y[0, -1] + (20.0 if b == 0.5e-6 else 0.0)
    assert abs(y_now - impulse_train(1.0, tau, [20, 20], [0, 0.5e-6], 3e-6)) < 1e-9


@pytest.mark.parametrize("tau_u", [0.5, 1.0, 2.0, 1.0 + 1e-9])
def test_exp_input_peak_is_where_the_slope_vanishes(tau_u):
    t_pk, y_pk = exp_input_peak(1.0, 1.0, 1.0, tau_u)
    s = solve_ivp(lambda t, y: np.exp(-t / tau_u) - y, (0, 10), [0.0], rtol=1e-12,
                  atol=1e-13, dense_output=True)
    assert abs(s.sol(t_pk)[0] - y_pk) < 1e-9
    assert abs(np.exp(-t_pk / tau_u) - y_pk) < 1e-9          # y' = u - y = 0


def test_sifting_orders():
    e1 = abs(sift(np.exp, 0.0, 0.1, "rect") - 1)
    e2 = abs(sift(np.exp, 0.0, 0.05, "rect") - 1)
    g1 = abs(sift(np.exp, 0.0, 0.1, "gauss") - 1)
    g2 = abs(sift(np.exp, 0.0, 0.05, "gauss") - 1)
    assert 1.9 < e1 / e2 < 2.1 and 3.9 < g1 / g2 < 4.1


def test_switch_on_phase_gives_no_transient():
    w, tau = 2 * np.pi * 50, 5e-3
    phi = no_transient_phase(w, tau)
    t = np.linspace(0, 0.05, 501)
    s = solve_ivp(lambda t, y: (np.sin(w * t + phi) - y) / tau, (0, 0.05), [0.0],
                  t_eval=t, rtol=1e-11, atol=1e-12)
    yp = np.sin(w * t + phi - phi) / np.sqrt(1 + (w * tau) ** 2)
    assert np.max(np.abs(s.y[0] - yp)) < 1e-7
