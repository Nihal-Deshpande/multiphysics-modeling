"""Chapter 2 exercises -- reference solutions as small, testable functions.

Run the tests with ``python -m pytest`` in this folder. The MATLAB/Octave
versions are in ch02_exercises.m, where the tests are the book_check lines.
"""
import numpy as np


# BEGIN ex1
def machine_eps():
    """Smallest power of two e with 1 + e != 1, found by halving."""
    e = 1.0
    while 1.0 + e / 2 != 1.0:
        e /= 2
    return e
# END ex1


# BEGIN ex2
def one_minus_cos_over_x2(x):
    """(1 - cos x) / x^2 without cancellation."""
    x = np.asarray(x, dtype=float)
    return 2.0 * np.sin(x / 2.0)**2 / x**2
# END ex2


# BEGIN ex4
def observed_order(errs):
    """Observed order between successive runs, each with half the step."""
    errs = np.asarray(errs, dtype=float)
    return np.log2(errs[:-1] / errs[1:])


def observed_order_three(S):
    """Observed order from three results S_N, S_2N, S_4N, without an exact answer."""
    S_N, S_2N, S_4N = (float(v) for v in S)
    return np.log2((S_N - S_2N) / (S_2N - S_4N))


def richardson(S_N, S_2N, p):
    """Richardson extrapolation for an error ~ K ds^p, and the error estimate of S_2N."""
    return (2**p * S_2N - S_N) / (2**p - 1), abs(S_2N - S_N) / (2**p - 1)
# END ex4


# BEGIN ex6
def midpoint_fixed(f, t_end, y0, n_steps):
    """Explicit midpoint method (a second-order Runge-Kutta method)."""
    dt = t_end / n_steps
    t = np.linspace(0.0, t_end, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0
    for k in range(n_steps):
        y_half = y[k] + dt / 2 * f(t[k], y[k])      # half an Euler step
        y[k + 1] = y[k] + dt * f(t[k] + dt / 2, y_half)
    return t, y
# END ex6


# BEGIN ex7
def euler_buggy(f, t_end, y0, n_steps):
    """Euler with a bug: the time passed to f is never advanced."""
    dt = t_end / n_steps
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0
    for k in range(n_steps):
        y[k + 1] = y[k] + dt * f(0.0, y[k])         # BUG: should be t[k]
    return np.linspace(0.0, t_end, n_steps + 1), y
# END ex7


# BEGIN ex10
def laplacian5(U, dx):
    """Five-point Laplacian at the interior nodes of a grid with spacing dx."""
    return (U[1:-1, 2:] + U[1:-1, :-2] + U[2:, 1:-1] + U[:-2, 1:-1]
            - 4.0 * U[1:-1, 1:-1]) / dx**2
# END ex10


# BEGIN ex14
def ladder(N, chi_left, right="dirichlet", chi_right=0.0, R_b=1.0):
    """Node potentials of a ladder of N equal unit resistors (Figure 2.2).

    Left end: Dirichlet chi_left. Right end: 'dirichlet' (chi_N = chi_right),
    'neumann' (no current leaves) or 'robin' (R_b, in units of one segment,
    to chi_right). Returns chi_0 .. chi_N.
    """
    A = np.zeros((N + 1, N + 1))
    b = np.zeros(N + 1)
    A[0, 0], b[0] = 1.0, chi_left                    # Dirichlet at node 0
    for k in range(1, N):                          # KCL at interior nodes
        A[k, k - 1], A[k, k], A[k, k + 1] = 1.0, -2.0, 1.0
    if right == "dirichlet":
        A[N, N], b[N] = 1.0, chi_right
    elif right == "neumann":                       # current from N-1 to N is zero
        A[N, N - 1], A[N, N] = 1.0, -1.0
    elif right == "robin":                         # in from N-1 = out through R_b
        A[N, N - 1], A[N, N], b[N] = 1.0, -1.0 - 1.0 / R_b, -chi_right / R_b
    return np.linalg.solve(A, b)
# END ex14


# BEGIN ex15
def central_difference(f, x, dx):
    """Second-order estimate of f'(x)."""
    return (f(x + dx) - f(x - dx)) / (2.0 * dx)
# END ex15


# BEGIN ex16
def best_step(f, dfdx, x, exponents=np.arange(-1.0, -14.01, -0.25)):
    """Step (from a sweep of powers of ten) that minimises the central-difference error."""
    steps = 10.0**exponents
    errs = np.abs(central_difference(f, x, steps) - dfdx)
    return steps[np.argmin(errs)]
# END ex16


# BEGIN ex17
def sphere_capacitance(a, b, eps_r, N, eps_0=8.8541878188e-12):
    """Capacitance of a spherical capacitor from (1/r^2) d/dr (r^2 dphi/dr) = 0 on N intervals."""
    r = np.linspace(a, b, N + 1); dr = r[1] - r[0]
    w = (0.5 * (r[:-1] + r[1:]))**2                # r^2 midway between nodes
    A = np.zeros((N + 1, N + 1)); rhs = np.zeros(N + 1)
    A[0, 0], rhs[0] = 1.0, 1.0                     # inner sphere at 1 V
    A[N, N] = 1.0                                  # outer sphere at 0 V
    for i in range(1, N):
        A[i, i - 1:i + 2] = [w[i - 1], -(w[i - 1] + w[i]), w[i]]
    phi = np.linalg.solve(A, rhs)
    return 4 * np.pi * eps_r * eps_0 * w[0] * (phi[0] - phi[1]) / dr
# END ex17


# BEGIN ex18
def robin_face_temperature(Bi, L=10e-3, k=36.0, q_V=1e7, T_0=20.0, T_inf=20.0):
    """Right-face temperature of the heater plate of Section 2.4 for a Biot number Bi."""
    h = Bi * k / L
    c1 = (q_V * L * (1 + Bi / 2) - h * (T_0 - T_inf)) / (k * (1 + Bi))
    return T_0 + c1 * L - q_V / (2 * k) * L**2
# END ex18


# BEGIN ex19
def steps_for_tolerance(max_error, n_trial, order, tol, grow=1.25):
    """Number of steps meeting tol: predict from error = K dt^order, then verify and refine."""
    e_0 = max_error(n_trial)
    n = int(np.ceil(n_trial * (e_0 / tol)**(1.0 / order)))
    while max_error(n) > tol:
        n = int(np.ceil(grow * n))
    return n
# END ex19


# BEGIN ex22
def growth_factor(method, z):
    """Growth factor G(z) of one step on y' = lambda y, z = lambda dt."""
    z = np.asarray(z, dtype=complex)
    return {"euler": 1 + z,
            "heun": 1 + z + z**2 / 2,
            "rk4": 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24,
            "backward_euler": 1 / (1 - z),
            "crank_nicolson": (1 + z / 2) / (1 - z / 2),
            "fe_be_average": ((1 + z) + 1 / (1 - z)) / 2}[method]


def stability_limit(method, z_lo=-10.0):
    """Most negative real z with |G(z)| <= 1 on [z, 0], by bisection."""
    a, b = z_lo, -1e-9                      # |G(a)| > 1, |G(b)| <= 1
    for _ in range(200):
        m = (a + b) / 2
        if abs(growth_factor(method, m)) > 1:
            a = m
        else:
            b = m
    return (a + b) / 2
# END ex22


# BEGIN ex13
def jet_rgb(x):
    """The 'jet' colour map as the usual piecewise-linear formula, x in [0, 1]."""
    x = np.asarray(x, dtype=float)
    ramp = lambda c: np.clip(1.5 - np.abs(4 * x - c), 0.0, 1.0)
    return np.stack([ramp(3.0), ramp(2.0), ramp(1.0)], axis=-1)


def relative_luminance(rgb):
    """Relative luminance of sRGB colours (IEC 61966-2-1 linearisation, BT.709 weights)."""
    c = np.asarray(rgb, dtype=float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055)**2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722])
# END ex13


# BEGIN ex25
def ab2_max_root(z):
    """Largest |xi| of xi^2 - (1 + 3z/2) xi + z/2 = 0, the AB2 growth factors."""
    return np.max(np.abs(np.roots([1.0, -(1 + 1.5 * z), 0.5 * z])))
# END ex25
