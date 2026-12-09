"""Tests for the Chapter 2 exercises: run ``python -m pytest`` in code/ch02."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import numpy as np
import pytest
from ch02_solutions import (machine_eps, one_minus_cos_over_x2, observed_order,
                            midpoint_fixed, euler_buggy, laplacian5, ladder)
from euler import euler_fixed


# BEGIN tests
def test_machine_eps():
    assert machine_eps() == np.finfo(float).eps


def test_stable_formula_small_x():            # compare with the Taylor series
    x = np.logspace(-10, -3, 50)
    series = 0.5 - x**2 / 24 + x**4 / 720
    assert np.allclose(one_minus_cos_over_x2(x), series, rtol=1e-14, atol=0)


@pytest.mark.parametrize("p", [1, 2, 4])
def test_observed_order_on_synthetic_errors(p):
    dt = 0.1 / 2.0**np.arange(5)
    assert np.allclose(observed_order(3.0 * dt**p), p)


def _rc_errors(solver):
    f = lambda t, y: np.array([1.0 - y[0]])       # tau = 1, y_inf = 1
    errs = []
    for N in [20, 40, 80, 160]:
        t, y = solver(f, 5.0, [0.0], N)
        errs.append(np.max(np.abs(y[:, 0] - (1 - np.exp(-t)))))
    return observed_order(errs)


def test_euler_is_first_order():
    assert _rc_errors(euler_fixed)[-1] == pytest.approx(1.0, abs=0.05)


def test_midpoint_is_second_order():
    assert _rc_errors(midpoint_fixed)[-1] == pytest.approx(2.0, abs=0.05)


def test_order_test_catches_a_bug():           # y' = cos t, y = sin t
    def p_of(solver):
        errs = []
        for N in [20, 40, 80, 160]:
            t, y = solver(lambda t, y: np.array([np.cos(t)]), 3.0, [0.0], N)
            errs.append(np.max(np.abs(y[:, 0] - np.sin(t))))
        return observed_order(errs)[-1]
    assert p_of(euler_fixed) == pytest.approx(1.0, abs=0.05)
    assert abs(p_of(euler_buggy)) < 0.1        # no convergence at all


def test_grid_index_convention():
    x, y = np.arange(4.0), np.arange(3.0)      # a non-square grid on purpose
    X, Y = np.meshgrid(x, y)
    U = X + 10 * Y
    assert U.shape == (3, 4) and U[2, 3] == x[3] + 10 * y[2]


def test_laplacian_exact_for_quadratics():
    x = np.linspace(-1, 1, 21)
    X, Y = np.meshgrid(x, x)
    assert np.allclose(laplacian5(X**2 + Y**2, x[1] - x[0]), 4.0)


def test_ladder_boundary_conditions():
    assert np.allclose(ladder(10, 1.0), np.linspace(1, 0, 11))             # Dirichlet
    assert np.allclose(ladder(10, 1.0, "neumann"), 1.0)                     # insulated end
    assert ladder(10, 1.0, "robin", 0.0, 1.0)[-1] == pytest.approx(1 / 11)  # 11 resistors
# END tests


def test_order_prediction_ex4():
    err = 2.0e-3                                  # given error, V
    for q in (1, 2):
        predicted = err / 4**q                    # step four times smaller
        assert abs(observed_order([err, predicted])[0] - 2 * q) < 1e-12


from ch02_solutions import (central_difference, best_step, sphere_capacitance,
                            robin_face_temperature, steps_for_tolerance)


def test_central_difference_is_second_order():
    errs = [abs(central_difference(np.sin, 0.5, dx) - np.cos(0.5))
            for dx in 0.1 / 2.0**np.arange(4)]
    assert abs(observed_order(errs)[-1] - 2) < 0.05


def test_best_step_near_theory():
    dx = best_step(np.cos, -np.sin(1.0), 1.0)
    dx_theory = (1.5 * np.finfo(float).eps)**(1 / 3)
    assert dx_theory / 10 < dx < dx_theory * 10


def test_sphere_capacitance_converges():
    a, b, er = 1e-3, 2e-3, 1.0
    exact = 4 * np.pi * er * 8.8541878188e-12 / (1 / a - 1 / b)
    errs = [abs(sphere_capacitance(a, b, er, N) / exact - 1) for N in (10, 20, 40)]
    assert abs(observed_order(errs)[-1] - 2) < 0.05 and errs[-1] < 1e-3


def test_robin_face_limits():
    T_N, T_D = robin_face_temperature(0.0), 20.0
    Bis = np.logspace(-3, 3, 13)
    T = np.array([robin_face_temperature(B) for B in Bis])
    assert np.all(np.diff(T) < 0)                      # more cooling, colder face
    assert abs(robin_face_temperature(1e-6) - T_N) < 1e-3
    assert abs(robin_face_temperature(1e6) - T_D) < 1e-3


def test_steps_for_tolerance_meets_it():
    from euler import euler_fixed
    err = lambda n: np.max(np.abs(euler_fixed(lambda t, y: -y, 5.0, [1.0], n)[1][:, 0]
                                  - np.exp(-np.linspace(0, 5, n + 1))))
    n = steps_for_tolerance(err, 20, 1, 1e-3)
    assert err(n) <= 1e-3


from ch02_solutions import growth_factor, stability_limit, ab2_max_root


@pytest.mark.parametrize("method, p", [("euler", 1), ("heun", 2), ("rk4", 4),
                                       ("backward_euler", 1), ("crank_nicolson", 2)])
def test_growth_factor_has_the_order_of_its_method(method, p):
    z = np.array([1e-2, 5e-3])
    err = np.abs(growth_factor(method, -z) - np.exp(-z))   # local error ~ z^(p+1)
    assert abs(np.log2(err[0] / err[1]) - (p + 1)) < 0.05


def test_stability_limits_on_the_real_axis():
    assert np.isclose(stability_limit("euler"), -2.0, atol=1e-9)
    assert np.isclose(stability_limit("heun"), -2.0, atol=1e-9)
    assert abs(stability_limit("rk4") + 2.785) < 1e-3


def test_ab2_is_stable_down_to_minus_one():
    assert ab2_max_root(-0.99) <= 1 and ab2_max_root(-1.01) > 1


def test_three_grid_order_without_exact_answer():          # Exercise 2.4
    from ch02_solutions import observed_order_three, richardson
    S = [1.0 + 3 * h**2 for h in (0.1, 0.05, 0.025)]           # exact value 1, unknown to the test
    assert abs(observed_order_three(S) - 2) < 1e-9
    S_R, e_est = richardson(S[1], S[2], 2)
    assert abs(S_R - 1) < 1e-12 and abs(e_est - (S[2] - 1)) < 1e-12


def test_jet_is_not_monotonic_in_luminance():              # Exercise 2.13
    from ch02_solutions import jet_rgb, relative_luminance
    x = np.linspace(0, 1, 256)
    Y_grey = relative_luminance(np.stack([x, x, x], axis=-1))
    Y_jet = relative_luminance(jet_rgb(x))
    assert np.all(np.diff(Y_grey) > 0)
    assert not np.all(np.diff(Y_jet) > 0)


def test_average_of_euler_results_is_not_crank_nicolson():  # Exercise 2.22
    from ch02_solutions import growth_factor, stability_limit
    z = -1.0
    assert abs(growth_factor("fe_be_average", z) - growth_factor("crank_nicolson", z)) > 0.05
    assert abs(stability_limit("fe_be_average") - (-1 - np.sqrt(5))) < 1e-9
