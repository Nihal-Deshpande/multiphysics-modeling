"""1D FDTD (Yee) for a light pulse hitting an absorbing glass half-space."""
import numpy as np

EPS_0 = 8.8541878188e-12      # vacuum permittivity, F/m
C_0 = 299792458.0             # speed of light in vacuum, m/s


def fdtd_glass(n_r, alpha, lam_0, cells_per_lam, d, snap_at=()):
    """Return reflectance, internal transmittance over d, and field snapshots.

    Lengths scale with the grid: all positions are given in vacuum wavelengths
    so a finer grid simulates the same physical problem.
    """
    # BEGIN setup
    sigma = alpha * n_r * EPS_0 * C_0          # conductivity giving alpha, S/m
    dx = lam_0 / cells_per_lam                 # cell size, m
    dt = dx / C_0                              # Courant number 1 in air, s
    imp_0 = 1.0 / (EPS_0 * C_0)                # impedance of free space, ohm
    c = cells_per_lam                          # cells per wavelength
    i_src, i_m0, i_g = c, 10 * c, 25 * c       # source, air monitor, glass surface
    i_m1 = i_g + c // 2                        # monitor just inside the glass
    i_m2 = i_m1 + int(round(d / dx))           # one thickness d further in
    N, n_steps = 85 * c, int(112.5 * c)        # cells, time steps
    eps_r = np.ones(N); eps_r[i_g:] = n_r**2
    sig = np.zeros(N);  sig[i_g:] = sigma
    loss = sig * dt / (2 * EPS_0 * eps_r)
    ce = (1 - loss) / (1 + loss)               # E update coefficients
    ch = imp_0 / eps_r / (1 + loss)
    t_0, width = 7.5 * c, 2.0 * c              # pulse centre and width, steps
    # END setup

    # BEGIN loop
    Ez = np.zeros(N); Hy = np.zeros(N)
    P = np.zeros((n_steps, 3))                 # power flow at the three monitors
    snaps = []
    for n in range(n_steps):
        Hy[:-1] += (Ez[1:] - Ez[:-1]) / imp_0  # H update (Faraday)
        Ez_left = Ez[1]                        # exact absorbing boundary at Courant 1
        Ez[1:] = ce[1:] * Ez[1:] + ch[1:] * (Hy[1:] - Hy[:-1])   # E update (Ampere)
        Ez[0] = Ez_left
        Ez[i_src] += np.exp(-((n - t_0) / width)**2) * np.sin(2 * np.pi * n / c)
        for k, m in enumerate((i_m0, i_m1, i_m2)):
            P[n, k] = -Ez[m] * 0.5 * (Hy[m] + Hy[m - 1])   # Poynting flux along +x
        if n in snap_at:
            snaps.append(Ez.copy())
    # END loop

    # BEGIN measure
    n_split = int(t_0) + (i_g - i_src)         # incident centre reaches the glass
    E_inc = P[:n_split, 0].sum()
    E_refl = -P[n_split:, 0].sum()
    R = E_refl / E_inc                         # reflectance
    T_int = P[:, 2].sum() / P[:, 1].sum()      # internal transmittance over d
    d_grid = (i_m2 - i_m1) * dx                # thickness actually sampled, m
    # END measure
    x = (np.arange(N) - i_g) * dx
    return R, T_int, d_grid, x, snaps
