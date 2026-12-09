"""Classical fourth-order Runge-Kutta with a fixed step (previewed in Ch. 1, taught in Ch. 3)."""
import numpy as np


# BEGIN rk4
def rk4_fixed(f, t_end, y0, n_steps):
    """Integrate dy/dt = f(t, y) from t = 0 to t_end in n_steps equal steps."""
    dt = t_end / n_steps
    t = np.linspace(0.0, t_end, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0
    for k in range(n_steps):
        k1 = f(t[k], y[k])
        k2 = f(t[k] + dt / 2, y[k] + dt / 2 * k1)
        k3 = f(t[k] + dt / 2, y[k] + dt / 2 * k2)
        k4 = f(t[k] + dt, y[k] + dt * k3)
        y[k + 1] = y[k] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y
# END rk4
