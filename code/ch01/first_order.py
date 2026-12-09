"""The one equation of Chapter 1.

    dy/ds = -(y - y_inf) / tau,   y(0) = y0

s is time t (circuits, heat, carriers) or depth x (light in a slab).
"""
import numpy as np


# BEGIN response
def first_order_response(s, y0, y_inf, tau):
    """Exact solution y(s) of dy/ds = -(y - y_inf)/tau with y(0) = y0."""
    return y_inf + (y0 - y_inf) * np.exp(-s / tau)
# END response


def time_to_reach(y_target, y0, y_inf, tau):
    """Value of s at which y first equals y_target (between y0 and y_inf)."""
    return tau * np.log((y0 - y_inf) / (y_target - y_inf))
