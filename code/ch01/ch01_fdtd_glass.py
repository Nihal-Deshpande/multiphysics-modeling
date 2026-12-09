"""Section 1.8 -- The glass problem from Maxwell's equations: 1D FDTD (optical).

The internal transmittance depends only on alpha*d, so glass that fills the
rest of the grid (a half-space) is simulated with the same alpha*d over a
monitor distance of 20 wavelengths as Worked Problem 1.3, on three grids; the
run ends before any wave returns from the far end of the grid.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check, figure_path
from fdtd1d import fdtd_glass

# BEGIN given
lam_0 = 1.0e-6                # centre wavelength of the pulse, m
n_r = 1.50                    # refractive index of the glass
alpha_d = 0.60                # absorption times thickness, as in WP 1.3
d = 20 * lam_0                # simulated thickness, m
grids = [20, 40, 80]          # cells per vacuum wavelength
# END given

# BEGIN study
alpha = alpha_d / d
R_F = ((n_r - 1) / (n_r + 1))**2               # Fresnel
err_R, err_T = [], []
for c in grids:
    R, T_int, d_grid, x, snaps = fdtd_glass(n_r, alpha, lam_0, c, d,
                                            snap_at=(24 * c, 48 * c, 80 * c))
    err_R.append((R - R_F) / R_F)
    err_T.append((T_int - np.exp(-alpha * d_grid)) / np.exp(-alpha * d_grid))
order_R = np.log2(err_R[1] / err_R[2])         # observed order of accuracy
c_fine = grids[-1]
updates = 2 * (85 * c_fine) * int(112.5 * c_fine)   # E and H updates on the finest grid (fdtd1d)
# END study

put("ch01.fdtd.lam", lam_0, unit=r"\micro\metre", scale=1e-6, digits=2)
put("ch01.fdtd.d", d, unit=r"\micro\metre", scale=1e-6, digits=2)
put("ch01.fdtd.alpha", alpha, unit=r"\per\metre", digits=3)
put("ch01.fdtd.sigma", alpha * n_r * 8.8541878188e-12 * 299792458.0,
    unit=r"\siemens\per\metre", digits=3)
put("ch01.fdtd.RF", R_F, digits=4)
put("ch01.fdtd.Tintexact", np.exp(-alpha_d), digits=4)
for c, eR, eT in zip(grids, err_R, err_T):
    put(f"ch01.fdtd.c{c}", c, digits=2)
    put(f"ch01.fdtd.R{c}", R_F * (1 + eR), digits=4, rtol=1e-6)
    put(f"ch01.fdtd.errR{c}", eR, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-5)
    put(f"ch01.fdtd.errT{c}", eT, unit=r"\percent", scale=1e-2, digits=2, rtol=1e-4)
put("ch01.fdtd.order", order_R, digits=3, rtol=1e-5)
put("ch01.fdtd.ordercoarse", np.log2(err_R[0] / err_R[1]), digits=3, rtol=1e-5)   # coarser pair
put("ch01.fdtd.cmat20", grids[0] / n_r, digits=3)
put("ch01.fdtd.updates", updates, digits=2)

# validation: on the finest grid FDTD must reproduce Fresnel and Beer-Lambert
check(abs(err_R[-1]) < 0.01, "FDTD reflectance differs from Fresnel")
check(abs(err_T[-1]) < 0.01, "FDTD transmittance differs from Beer-Lambert")

# figure (Python only): snapshots on the finest grid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
x_um = x * 1e6
fig, axs = plt.subplots(3, 1, figsize=(4.05, 2.7), sharex=True, constrained_layout=True)   # printed at 0.75 linewidth
amp = np.abs(snaps[0]).max()
labels = ["(a) pulse approaching the glass", "(b) reflected and transmitted pulses",
          "(c) transmitted pulse decaying as it travels"]
for ax, Ez, lab in zip(axs, snaps, labels):
    ax.axvspan(0, x_um[-1], color="0.9")
    ax.plot(x_um, Ez / amp, "k", lw=0.5)
    xg = x_um[x_um >= 0]
    env = (2 / (1 + n_r)) * np.exp(-alpha * xg * 1e-6 / 2)   # Fresnel amplitude x Beer-Lambert
    ax.plot(xg, env, "k--", lw=0.8)
    ax.set(ylim=(-1.2, 1.2), ylabel=r"$E_z/E_\mathrm{max}$")
    ax.text(0.99, 0.07, lab, transform=ax.transAxes, fontsize=7, ha="right")
axs[-1].set(xlabel=r"position $x$ / $\mu$m (glass for $x > 0$, shaded)",
            xlim=(x_um[0], x_um[-1]))
fig.savefig(figure_path("ch01_fdtd_snapshots.pdf"))
