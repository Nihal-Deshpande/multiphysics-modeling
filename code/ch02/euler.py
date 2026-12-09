"""Explicit (forward) Euler with a fixed step: the first ODE solver of the book."""
import numpy as np


# BEGIN euler
def euler_fixed(f, t_end, y0, n_steps):
    """Integrate dy/dt = f(t, y) from t = 0 to t_end in n_steps equal steps."""
    dt = t_end / n_steps
    t = np.linspace(0.0, t_end, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0
    for k in range(n_steps):
        y[k + 1] = y[k] + dt * f(t[k], y[k])     # follow the slope for one step
    return t, y
# END euler
