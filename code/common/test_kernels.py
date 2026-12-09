"""Convergence tests of the shared numerical kernels against exact solutions.

The Python/Octave comparison of the build catches porting errors, but not an
error that both twins share because one algorithm was ported statement by
statement. These tests compare each kernel with an exact solution instead
and measure its observed order of accuracy.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "ch01"), str(CODE / "ch02")]
from rk4 import rk4_fixed                    # noqa: E402
from odesolvers import ode_fixed, dp45       # noqa: E402
from fdtd1d import fdtd_glass                # noqa: E402


def f(t, y):
    return -y                                # y' = -y, y(0) = 1: y(1) = 1/e


def jac(t, y):
    return -np.eye(len(y))


def observed_order(err_coarse, err_fine):
    return math.log2(err_coarse / err_fine)


def require(condition, message):
    if not condition:
        pytest.fail(message)


def test_rk4_fixed_global_order_4():
    errs = []
    for n in (20, 40):
        t, y = rk4_fixed(f, 1.0, np.array([1.0]), n)
        errs.append(abs(np.ravel(y[-1])[0] - math.exp(-1.0)))
    p = observed_order(*errs)
    require(3.8 < p < 4.2, f"rk4_fixed: observed order {p:.3f}, expected 4")


ORDERS = {"euler": 1, "heun": 2, "midpoint": 2, "rk4": 4, "ab2": 2,
          "backward_euler": 1, "crank_nicolson": 2, "bdf2": 2}


@pytest.mark.parametrize("method", sorted(ORDERS))
def test_ode_fixed_global_order(method):
    errs = []
    for n in (40, 80):
        t, y = ode_fixed(method, f, jac, 1.0, np.array([1.0]), n)
        errs.append(abs(y[-1, 0] - math.exp(-1.0)))
    p = observed_order(*errs)
    require(abs(p - ORDERS[method]) < 0.2,
            f"{method}: observed order {p:.3f}, expected {ORDERS[method]}")


def test_dp45_error_follows_tolerance():
    prev = math.inf
    for rtol in (1e-4, 1e-6, 1e-8, 1e-10):
        t, y, nfev, rejected = dp45(f, 1.0, np.array([1.0]), rtol, rtol * 1e-3)
        err = abs(np.ravel(y[-1])[0] - math.exp(-1.0))
        require(err < 1e2 * rtol, f"dp45: error {err:.3g} at rtol {rtol:g}")
        require(err < prev, f"dp45: error does not fall with rtol ({err:.3g} >= {prev:.3g})")
        prev = err


def test_fdtd_reflectance_converges_to_fresnel_at_order_2():
    n_r = 1.5
    exact = ((n_r - 1) / (n_r + 1))**2       # normal-incidence Fresnel reflectance
    errs = []
    for cells in (20, 40):
        R, T_int, d, x, snaps = fdtd_glass(n_r, 0.0, 1e-6, cells, 2e-6)
        require(abs(T_int - 1.0) < 1e-9, f"lossless glass: T_int = {T_int!r}")
        errs.append(abs(R - exact))
    p = observed_order(*errs)
    require(1.8 < p < 2.2, f"fdtd: observed order {p:.3f}, expected 2")
