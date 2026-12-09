"""Chapter 3 exercises -- reference solutions as small, testable functions.

Run the tests with ``python -m pytest`` in this folder. The MATLAB/Octave
versions are in ch03_exercises.m, where the tests are the book_check lines.
"""
import numpy as np


# BEGIN ex1
def step_response(t, tau, K, u, y0=0.0):
    """y(t) of tau dy/dt + y = K u for a step of size u at t = 0."""
    t = np.asarray(t, dtype=float)
    y_inf = K * u
    return y_inf + (y0 - y_inf) * np.exp(-t / tau)
# END ex1


# BEGIN ex2
def rise_time(t, y, y_final, lo=0.1, hi=0.9):
    """10-90 % rise time of a rising record, by linear interpolation."""
    t, y = np.asarray(t, float), np.asarray(y, float) / y_final

    def crossing(level):
        i = np.argmax(y >= level)                 # first sample at or above
        return t[i - 1] + (level - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1])
    return crossing(hi) - crossing(lo)
# END ex2


# BEGIN ex4
def square_wave_extremes(T, tau, V):
    """Steady max and min of an RC output driven by a 50 % square wave 0..V."""
    q = np.exp(-T / (2 * tau))
    v_max = V / (1 + q)
    return v_max, V - v_max


def f_max_logic(tau, V, hi=0.7, lo=0.3):
    """Highest square-wave frequency whose output still crosses both thresholds."""
    # v_max = V / (1 + q) >= hi V  and  v_min = V q / (1 + q) <= lo V
    q = min(1 / hi - 1, lo / (1 - lo))
    return 1 / (-2 * tau * np.log(q))
# END ex4


# BEGIN ex5
def duhamel(u, t, tau, K=1.0):
    """Response from rest of tau dy/dt + y = K u(t) to sampled u, by convolution.

    y(t_n) = integral_0^t_n (K / tau) exp(-(t_n - s) / tau) u(s) ds, trapezoid rule.
    """
    t, u = np.asarray(t, float), np.asarray(u, float)
    y = np.zeros_like(t)
    for n in range(1, t.size):
        g = K / tau * np.exp(-(t[n] - t[:n + 1]) / tau) * u[:n + 1]
        y[n] = np.sum((g[1:] + g[:-1]) / 2 * np.diff(t[:n + 1]))
    return y
# END ex5


# BEGIN ex6
def char_length(shape, size):
    """V/A for a 'sphere' (diameter), a long 'cylinder' (diameter) or a
    'plate' cooled on both faces (thickness)."""
    return {"sphere": size / 6, "cylinder": size / 4, "plate": size / 2}[shape]


def biot(shape, size, h, k):
    return h * char_length(shape, size) / k
# END ex6


# BEGIN ex8
def fit_tau(t, v, v_min):
    """Time constant from a straight-line fit of ln v, using samples v >= v_min."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    m = v >= v_min
    slope = np.polyfit(t[m], np.log(v[m]), 1)[0]
    return -1 / slope
# END ex8


# BEGIN ex9
def three_point_tau(y1, y2, y3, dt):
    """tau and the final value from three equally spaced readings of a decay."""
    tau = dt / np.log((y1 - y2) / (y2 - y3))
    y_inf = (y1 * y3 - y2**2) / (y1 + y3 - 2 * y2)
    return tau, y_inf
# END ex9


# BEGIN ex15
def bulk_and_surface(W1, tau1, W2, tau2):
    """Bulk lifetime and surface recombination velocity from two wafers,
    1/tau_eff = 1/tau_b + 2 S / W."""
    A = np.array([[1.0, 2 / W1], [1.0, 2 / W2]])
    inv_tb, S = np.linalg.solve(A, [1 / tau1, 1 / tau2])
    return 1 / inv_tb, S
# END ex15


# BEGIN ex14
def sphere_roots(Bi, n):
    """First n roots of 1 - z cot z = Bi, one in each ((j-1) pi, j pi), by bisection."""
    g = lambda x: 1 - x * np.cos(x) / np.sin(x) - Bi
    z = np.zeros(n)
    for j in range(1, n + 1):
        a, b = (j - 1) * np.pi + 1e-9, j * np.pi - 1e-9
        for _ in range(200):
            m = (a + b) / 2
            if g(m) > 0:
                b = m
            else:
                a = m
        z[j - 1] = (a + b) / 2
    return z
# END ex14


# BEGIN ex20
def bvp_direct(W, L, D, S, N, dn0=1.0):
    """Grid solution of dn'' = dn/L^2, dn(0) = dn0, -D dn'(W) = S dn(W) (S = inf: ohmic)."""
    h = W / N
    A = np.zeros((N + 1, N + 1)); b = np.zeros(N + 1)
    A[0, 0] = 1.0; b[0] = dn0
    for i in range(1, N):
        A[i, i - 1:i + 2] = [1.0, -2.0 - (h / L)**2, 1.0]
    if np.isinf(S):
        A[N, N] = 1.0
    else:
        A[N, N - 1:N + 1] = [2.0, -2.0 - (h / L)**2 - 2 * h * S / D]
    return np.linspace(0.0, W, N + 1), np.linalg.solve(A, b)


def bvp_shoot(W, L, D, S, dn0=1.0):
    """Shooting: two initial-value runs, combined to meet the end condition. Returns dn(W)."""
    from scipy.integrate import solve_ivp
    ends = [solve_ivp(lambda x, y: [y[1], y[0] / L**2], (0, W), [dn0, sl],
                      rtol=1e-12, atol=1e-14).y[:, -1] for sl in (0.0, 1.0 / L)]
    g = lambda e: e[0] if np.isinf(S) else D * e[1] + S * e[0]
    a = g(ends[0]) / (g(ends[0]) - g(ends[1]))
    return (1 - a) * ends[0][0] + a * ends[1][0]
# END ex20


# BEGIN ex21
def pi_poly(u, tau, K=1.0):
    """Particular integral of tau y' + y = K sum_k u[k] t^k (no CF term).

    Undetermined coefficients: a_n = K u_n, then a_k = K u_k - (k+1) tau a_{k+1}.
    Returns the coefficients a[k] of y_p = sum_k a[k] t^k.
    """
    u = np.asarray(u, dtype=float)
    a = np.zeros_like(u)
    n = len(u) - 1
    a[n] = K * u[n]
    for k in range(n - 1, -1, -1):
        a[k] = K * u[k] - (k + 1) * tau * a[k + 1]
    return a
# END ex21


# BEGIN ex22
def impulse_train(y0, tau, jumps, times, t):
    """y(t) of tau y' + y = sum_j J_j tau delta(t - t_j): each impulse adds J_j to y."""
    t = np.asarray(t, dtype=float)
    y = y0 * np.exp(-t / tau)
    for J, tj in zip(jumps, times):
        y = y + J * np.exp(-(t - tj) / tau) * (t >= tj)
    return y
# END ex22


# BEGIN ex23
def exp_input_peak(K, U, tau, tau_u):
    """Peak time and value of the response from rest to u = U e^{-t/tau_u}."""
    if np.isclose(tau_u, tau):
        return tau, K * U / np.e
    t_pk = tau * tau_u / (tau_u - tau) * np.log(tau_u / tau)
    y_pk = K * U * tau_u / (tau_u - tau) * (np.exp(-t_pk / tau_u) - np.exp(-t_pk / tau))
    return t_pk, y_pk
# END ex23


# BEGIN ex24
def sift(f, a, Tw, shape="rect", n=20001):
    """int f(t) d_w(t - a) dt for a unit-area pulse of width Tw starting (rect)
    or centred (gauss, standard deviation Tw) at a."""
    if shape == "rect":
        t = np.linspace(a, a + Tw, n)
        w = np.full_like(t, 1 / Tw)
    else:
        t = np.linspace(a - 12 * Tw, a + 12 * Tw, n)
        w = np.exp(-0.5 * ((t - a) / Tw) ** 2) / (Tw * np.sqrt(2 * np.pi))
    return np.trapezoid(f(t) * w, t)
# END ex24


# BEGIN ex25
def no_transient_phase(omega, tau):
    """Switch-on phase phi of u = U sin(omega t + phi) that starts a system at
    rest without a transient: y_p(0) = 0, i.e. phi equals the phase lag."""
    return np.arctan(omega * tau)
# END ex25
