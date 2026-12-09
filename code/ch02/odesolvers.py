"""Fixed-step ODE methods of Chapter 2 and an adaptive Dormand-Prince 5(4) solver.

Every method integrates dy/dt = f(t, y), y(0) = y0, from t = 0 to t_end.
Implicit methods solve their step equation with Newton's method and need the
Jacobian J(t, y) = df/dy as a matrix. The MATLAB/Octave twins are
ode_fixed.m and dp45.m, written line for line the same.
"""
import numpy as np

EXPLICIT = ("euler", "heun", "midpoint", "rk4", "ab2")
IMPLICIT = ("backward_euler", "crank_nicolson", "bdf2")


def _newton(g, dg, y_guess):
    """Solve g(y) = 0 for a vector y, starting from y_guess."""
    y = y_guess.copy()
    for _ in range(20):
        dy = np.linalg.solve(dg(y), -g(y))
        y = y + dy
        if np.max(np.abs(dy)) <= 1e-14 * (1.0 + np.max(np.abs(y))):
            break
    return y


def ode_fixed(method, f, J, t_end, y0, n_steps):
    """Return t (n_steps + 1) and y (n_steps + 1 by len(y0)) for one fixed-step method."""
    dt = t_end / n_steps
    t = np.linspace(0.0, t_end, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0
    I = np.eye(len(y0))
    f_old = None
    for k in range(n_steps):
        tk, yk = t[k], y[k]
        fk = f(tk, yk)
        if method == "euler":
            y[k + 1] = yk + dt * fk
        elif method == "heun":                      # explicit trapezoid, RK2
            k2 = f(tk + dt, yk + dt * fk)
            y[k + 1] = yk + dt * (fk + k2) / 2
        elif method == "midpoint":                  # explicit midpoint, RK2
            k2 = f(tk + dt / 2, yk + dt / 2 * fk)
            y[k + 1] = yk + dt * k2
        elif method == "rk4":
            k2 = f(tk + dt / 2, yk + dt / 2 * fk)
            k3 = f(tk + dt / 2, yk + dt / 2 * k2)
            k4 = f(tk + dt, yk + dt * k3)
            y[k + 1] = yk + dt * (fk + 2 * k2 + 2 * k3 + k4) / 6
        elif method == "ab2":                       # Adams-Bashforth 2, Heun start
            if k == 0:
                k2 = f(tk + dt, yk + dt * fk)
                y[k + 1] = yk + dt * (fk + k2) / 2
            else:
                y[k + 1] = yk + dt * (3 * fk - f_old) / 2
        elif method == "backward_euler":
            t1 = tk + dt
            y[k + 1] = _newton(lambda z: z - yk - dt * f(t1, z),
                               lambda z: I - dt * J(t1, z), yk + dt * fk)
        elif method == "crank_nicolson":           # implicit trapezoidal rule
            t1 = tk + dt
            y[k + 1] = _newton(lambda z: z - yk - dt / 2 * (fk + f(t1, z)),
                               lambda z: I - dt / 2 * J(t1, z), yk + dt * fk)
        elif method == "bdf2":                      # BDF2, Crank-Nicolson start
            t1 = tk + dt
            if k == 0:
                y[k + 1] = _newton(lambda z: z - yk - dt / 2 * (fk + f(t1, z)),
                                   lambda z: I - dt / 2 * J(t1, z), yk + dt * fk)
            else:
                ym = y[k - 1]
                y[k + 1] = _newton(lambda z: z - 4 / 3 * yk + ym / 3 - 2 / 3 * dt * f(t1, z),
                                   lambda z: I - 2 / 3 * dt * J(t1, z), yk + dt * fk)
        else:
            raise ValueError(f"unknown method {method!r}")
        f_old = fk
    return t, y


# Dormand-Prince 5(4) coefficients (the pair behind ode45 and RK45)
DP_C = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1])
DP_A = [[],
        [1 / 5],
        [3 / 40, 9 / 40],
        [44 / 45, -56 / 15, 32 / 9],
        [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
        [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
        [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]]
DP_B5 = np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0])
DP_B4 = np.array([5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200,
                  187 / 2100, 1 / 40])


def dp45(f, t_end, y0, rtol, atol):
    """Adaptive Dormand-Prince 5(4). Returns t, y, number of f calls, rejected steps."""
    t, y = 0.0, np.array(y0, dtype=float)
    ts, ys = [t], [y.copy()]
    h = t_end / 100.0
    k1 = f(t, y)
    nfev, rejected = 1, 0
    while t < t_end * (1 - 1e-12):
        h = min(h, t_end - t)
        k = [k1]
        for i in range(1, 7):
            yi = y.copy()
            for a, kj in zip(DP_A[i], k):
                yi = yi + h * a * kj
            k.append(f(t + DP_C[i] * h, yi))
        nfev += 6
        y5, e = y.copy(), np.zeros_like(y)
        for b5, b4, kj in zip(DP_B5, DP_B4, k):
            y5 = y5 + h * b5 * kj
            e = e + h * (b5 - b4) * kj
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        err = np.max(np.abs(e) / scale)
        if err <= 1.0:                               # accept: the fifth-order value
            t, y = t + h, y5
            k1 = k[6]                                # first stage of the next step
            ts.append(t); ys.append(y.copy())
        else:
            rejected += 1
        fac = 5.0 if err == 0 else min(5.0, max(0.2, 0.9 * err**(-1 / 5)))
        h = h * fac
    return np.array(ts), np.array(ys), nfev, rejected
