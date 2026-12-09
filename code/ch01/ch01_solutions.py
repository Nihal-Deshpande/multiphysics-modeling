"""Chapter 1 exercises -- reference solutions as small, testable functions.

Each exercise in the book asks you to write one of these functions in Python,
MATLAB or Octave and make it pass the tests in test_ch01_solutions.py
(run ``python -m pytest`` in this folder). The MATLAB/Octave versions are in
ch01_exercises.m, where the tests are the check() / book_check lines.
"""
import numpy as np


# BEGIN ex1
def tau_rc(R, C):
    """Time constant of an RC pair, s. Rejects non-physical inputs."""
    if R <= 0 or C <= 0:
        raise ValueError("R and C must be positive")
    return R * C
# END ex1


# BEGIN ex2
def fraction_left(n):
    """Fraction of the initial distance to equilibrium left after n time constants."""
    return np.exp(-np.asarray(n, dtype=float))
# END ex2


# BEGIN bisect
def bisect(f, a, b, tol=1e-12, max_iter=200):
    """Root of f between a and b (f(a), f(b) of opposite sign), by bisection."""
    fa = f(a)
    if fa * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    for _ in range(max_iter):
        m = 0.5 * (a + b)
        fm = f(m)
        if fm == 0 or (b - a) / 2 < tol * max(1.0, abs(m)):
            return m
        if fa * fm < 0:
            b = m
        else:
            a, fa = m, fm
    return 0.5 * (a + b)
# END bisect


# BEGIN ex7
def number_of_groups(D):
    """Buckingham Pi: number of dimensionless groups from a dimension matrix.

    D has one column per quantity and one row per base dimension (L M T I Th N).
    """
    D = np.asarray(D, dtype=float)
    return D.shape[1] - np.linalg.matrix_rank(D)
# END ex7


# BEGIN ex9
def energy_balance(t, v, R, C, V_s, include_resistor=True):
    """Relative residual of source = capacitor + resistor energy for an RC charge."""
    i = (V_s - v) / R
    E_source = np.trapezoid(V_s * i, t)
    E_cap = 0.5 * C * (v[-1]**2 - v[0]**2)
    E_res = np.trapezoid(R * i**2, t) if include_resistor else 0.0
    return (E_source - E_cap - E_res) / E_source
# END ex9


# BEGIN ex13
def maclaurin_exp(x, n):
    """n-th order Maclaurin polynomial of exp(x); x may be an array."""
    x = np.asarray(x, dtype=float)
    term, total = np.ones_like(x), np.ones_like(x)
    for k in range(1, n + 1):
        term = term * x / k
        total = total + term
    return total
# END ex13


# BEGIN ex14
def diode_small_signal(I_bias, dV, V_T=0.025852):
    """Exact and small-signal current change of an ideal diode biased at I_bias."""
    exact = I_bias * (np.exp(dV / V_T) - 1.0)      # I_s e^(V/V_T) >> I_s at the bias
    linear = dV / (V_T / I_bias)                   # dV / r_d
    return exact, linear
# END ex14


# BEGIN ex15
def radiation_equals_convection(h_c, eps, T_inf_K, sigma=5.670374419e-8):
    """Surface temperature (K) at which radiation carries as much heat as convection."""
    f = lambda T: eps * sigma * (T**4 - T_inf_K**4) - h_c * (T - T_inf_K)
    return bisect(f, T_inf_K + 1e-3, T_inf_K + 2000.0)
# END ex15


# BEGIN ex16
def compound_fraction(n):
    """Fraction left after one time constant in n equal rate-law steps, (1 - 1/n)^n."""
    return (1.0 - 1.0 / n) ** n
# END ex16


# BEGIN ex17
def cf_pi(t, tau, K, u, y0):
    """Complementary function and particular integral of tau y' + y = K u for a
    constant input u and initial value y0."""
    pi_ = K * u + 0.0 * np.asarray(t, dtype=float)
    cf = (y0 - K * u) * np.exp(-np.asarray(t, dtype=float) / tau)
    return cf, pi_


def cf_below(tau, K, u, y0, frac):
    """Time after which |CF| is smaller than frac times |PI| (constant input)."""
    return tau * np.log(abs(y0 - K * u) / (frac * abs(K * u)))
# END ex17


# BEGIN ex18
def heat_peak(x, t, s0, D, dT0):
    """Spreading Gaussian, an exact solution of the 1D heat equation."""
    s2 = s0**2 + 2 * D * t
    return dT0 * s0 / np.sqrt(s2) * np.exp(-x**2 / (2 * s2))
# END ex18


# BEGIN ex19
def box_centre(n_terms, V_lid=100.0):
    """Centre potential of a square box with a lid at V_lid, n_terms odd terms."""
    n = np.arange(1, 2 * n_terms, 2)
    a = n * np.pi
    r = np.exp(-a / 2) * (1 - np.exp(-a)) / (1 - np.exp(-2 * a))   # sinh(a/2)/sinh(a)
    return np.sum(4 * V_lid / a * r * np.sin(a / 2))
# END ex19


# BEGIN ex20
def terminal_current(dn, N_A, mu_n, mu_p, ell, w, H, V_b, e=1.602176634e-19):
    """Measured output of the photoconductor of Worked Problem 1.4: the
    terminal current (G_0 + Delta G) V_b for an excess density dn (1/m^3)."""
    G_0 = e * mu_p * N_A * w * H / ell
    dG = e * (mu_n + mu_p) * dn * w * H / ell
    return (G_0 + dG) * V_b
# END ex20
