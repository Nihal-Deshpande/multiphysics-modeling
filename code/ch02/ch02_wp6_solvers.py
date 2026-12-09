"""Worked Problem 2.6 -- Direct and iterative solution of a ladder (electrical/thermal)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, figure_path, check


# BEGIN solve
def thomas(lower, diag, upper, b):
    """Solve a tridiagonal system: Gaussian elimination (LU) without the zeros."""
    n = len(diag)
    d, r = diag.astype(float).copy(), b.astype(float).copy()
    for i in range(1, n):                      # forward elimination = the L of LU
        w = lower[i - 1] / d[i - 1]
        d[i] -= w * upper[i - 1]
        r[i] -= w * r[i - 1]
    u = np.zeros(n)
    u[-1] = r[-1] / d[-1]
    for i in range(n - 2, -1, -1):             # back substitution = the U of LU
        u[i] = (r[i] - upper[i] * u[i + 1]) / d[i]
    return u


def gauss_seidel(N, tol=1e-8, max_iter=10**6):
    """Red-black Gauss-Seidel for -u'' = 1, u(0) = u(1) = 0, on N intervals."""
    dx = 1.0 / N
    u = np.zeros(N + 1); f = np.ones(N + 1)
    history = []
    for it in range(1, max_iter + 1):
        for start in (1, 2):                   # odd nodes, then even nodes
            u[start:N:2] = 0.5 * (u[start - 1:N - 1:2] + u[start + 1:N + 1:2]
                                  + dx**2 * f[start:N:2])
        res = f[1:N] + (u[:-2] - 2 * u[1:-1] + u[2:]) / dx**2
        history.append(np.max(np.abs(res)))
        if history[-1] < tol * np.max(np.abs(f)):
            return u, it, np.array(history)
    raise RuntimeError("Gauss-Seidel did not converge")


Ns = [10, 20, 40, 80]
iters, err_direct, err_gs = [], [], []
for N in Ns:
    x = np.linspace(0.0, 1.0, N + 1); dx = 1.0 / N
    n = N - 1                                  # interior nodes
    u_in = thomas(-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1), dx**2 * np.ones(n))
    u_direct = np.concatenate(([0.0], u_in, [0.0]))
    u_gs, it, hist = gauss_seidel(N)
    exact = x * (1 - x) / 2                    # the grid is exact for a parabola
    iters.append(it)
    err_direct.append(np.max(np.abs(u_direct - exact)))
    err_gs.append(np.max(np.abs(u_gs - exact)))
    if N == 40:
        hist40 = hist
iters = np.array(iters)
growth = iters[-1] / iters[-2]                 # per doubling of N
rate = (hist40[-1] / hist40[9])**(1 / (len(hist40) - 10))   # residual factor per sweep
rho_theory = np.cos(np.pi / 40)**2             # Gauss-Seidel factor for this matrix
# END solve

for N, it in zip(Ns, iters):
    put(f"ch02.solve.iter{N}", it, fixed=0)
put("ch02.solve.growth", growth, digits=3, rtol=1e-6)
put("ch02.solve.rate", rate, fixed=4, rtol=1e-6)
put("ch02.solve.rhotheory", rho_theory, fixed=4)
n_80 = Ns[-1] - 1                                      # unknowns for N = 80
put("ch02.solve.flopsthomas", 8 * n_80, fixed=0)       # about 8 operations per unknown
put("ch02.solve.flopsgs", int(iters[-1]) * 4 * n_80, fixed=0)   # 4 per unknown per sweep
put("ch02.solve.errgs", err_gs[-1], digits=2, rtol=1e-6)
check(max(err_direct) < 1e-12, "ch02_wp6_solvers.py: direct: exact to rounding")
check(err_gs[-1] < 1e-6, "ch02_wp6_solvers.py: iterative: as close as its tolerance allows")
check(3.5 < growth < 4.5, "ch02_wp6_solvers.py: iterations grow like N^2")
check(abs(rate - rho_theory) < 1e-3, "ch02_wp6_solvers.py: linear convergence at the predicted rate")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.4))
ax[0].semilogy(np.arange(1, len(hist40) + 1), hist40, "k-", lw=1.0)
ax[0].set_xlabel("sweep"); ax[0].set_ylabel("max. residual")
ax[0].set_title("(a) Gauss\u2013Seidel, $N = 40$", fontsize=8)
ax[1].loglog(Ns, iters, "ko-", ms=3.5, mfc="white", lw=0.8, label="Gauss\u2013Seidel sweeps")
ax[1].loglog(Ns, iters[-1] * (np.array(Ns) / Ns[-1])**2, ":", color="0.5", lw=0.8,
             label=r"$\propto N^2$")
ax[1].set_xlabel(r"intervals $N$"); ax[1].set_ylabel("sweeps to converge")
ax[1].set_xticks(Ns); ax[1].set_xticklabels([str(N) for N in Ns]); ax[1].minorticks_off()
ax[1].set_title("(b) cost grows with the grid", fontsize=8)
ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(figure_path("ch02_solvers.pdf"))
