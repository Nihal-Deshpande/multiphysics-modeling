"""Worked Problem 3.3 -- Reading a time constant from digitised data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import check, put, figure_path

# BEGIN given
tau = 20e-6            # true decay time, s
V0 = 1.0               # starting amplitude, V
FS, bits = 1.1, 10     # ADC full scale (V) and resolution
dt, n = 1e-6, 201      # sample period (s) and number of samples
# END given

# BEGIN solve
lsb = FS / 2**bits
t = np.arange(n) * dt
code = np.floor(V0 * np.exp(-t / tau) / lsb + 0.5)   # round to the nearest code
v = code * lsb


def logfit(mask):
    """Straight line through ln v: slope = -1/tau."""
    p = np.polyfit(t[mask], np.log(v[mask]), 1)
    return -1 / p[0]


tau_good = logfit(code >= 20)            # only samples well above the LSB
tau_all = logfit(code >= 1)              # every non-zero sample
# weighted log fit: var(ln v) = (sigma/v)^2, so each squared residual is
# weighted by v^2; numpy's w multiplies the residual, hence w = v
nzm = code >= 1
tau_w = -1 / np.polyfit(t[nzm], np.log(v[nzm]), 1, w=v[nzm])[0]
# area method: tau = integral of v / v(0), trapezoid rule on all samples
tau_area = np.sum((v[1:] + v[:-1]) / 2) * dt / v[0]
n_good, n_all = int(np.sum(code >= 20)), int(np.sum(code >= 1))

# why the low samples bias the fit: censoring at 0.5 LSB and a plateau at code 1
true_lsb = V0 * np.exp(-t / tau) / lsb               # true value in LSB
one = code == 1
n_one, n_zero = int(np.sum(one)), int(np.sum(code == 0))
one_lo, one_hi = true_lsb[one].min(), true_lsb[one].max()
low = (code >= 1) & (code < 20)
mean_log = np.mean(np.log(code[low] / true_lsb[low]))   # > 0: the tail is rounded up
tau_two = logfit(code >= 2)                          # leave out code 1 only

# baseline offset of one LSB in the area method
tau_area_off = np.sum((v[1:] + v[:-1]) / 2 + lsb) * dt / v[0]
# parts of the area-method error: trapezoid rule on exact samples, rounding
# of the zero codes (all rounded down), of the non-zero codes, and of v(0)
ve = V0 * np.exp(-t / tau)
def area_int(y):
    return np.sum((y[1:] + y[:-1]) / 2) * dt
e_trap = (area_int(ve) / ve[0] / tau - 1) * 100
dz = np.where(code == 0, v - ve, 0.0)
dnz = np.where(code >= 1, v - ve, 0.0)
e_zero = area_int(dz) / ve[0] / tau * 100
e_nonzero = area_int(dnz) / ve[0] / tau * 100
e_v0 = (ve[0] / v[0] - 1) * 100


def nlls(tt, y):
    """Fit A exp(-t/tau) + c by least squares; tau by golden section, A and c
    linear. Returns tau and its standard uncertainty from the covariance."""
    def ssr(ta):
        X = np.column_stack([np.exp(-tt / ta), np.ones_like(tt)])
        p = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ p
        return r @ r, p
    a, b, g = 5e-6, 80e-6, (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = ssr(c)[0], ssr(d)[0]
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = ssr(c)[0]
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = ssr(d)[0]
    ta = (a + b) / 2
    S, p = ssr(ta)
    E = np.exp(-tt / ta)
    J = np.column_stack([E, p[0] * tt / ta**2 * E, np.ones_like(tt)])
    cov = S / (len(tt) - 3) * np.linalg.inv(J.T @ J)
    return ta, np.sqrt(cov[1, 1])


tau_nl, u_nl = nlls(t, v)                            # every sample, zeros included

# noise before the converter: sigma = 1 LSB, M records, the same pseudo-random
# numbers in Python and MATLAB/Octave (Park-Miller generator, Box-Muller)
sigma, M = 1.0, 1000
m_pm, x_pm = 2147483647, 12345
uni = np.empty(2 * M * n)
for k in range(2 * M * n):
    x_pm = (16807 * x_pm) % m_pm
    uni[k] = x_pm / m_pm
uni = uni.reshape(M, n, 2)
# chosen for bit-identical twins, not for statistical quality; for new work use
# numpy.random.default_rng(seed). Only the cosine branch of each pair is used.
noise = sigma * np.sqrt(-2 * np.log(uni[..., 0])) * np.cos(2 * np.pi * uni[..., 1])
check(abs(noise.mean()) < 0.01 and abs(noise.std() - 1) < 0.01,
      "ch03_wp3_lifetime: abs(noise.mean()) < 0.01 and abs(noise.std() - 1) < 0.01")
# the converter is unipolar: a noisy input below zero reads as code 0
mc = np.empty((M, 6))
for k in range(M):
    raw = np.floor(true_lsb + noise[k] + 0.5)
    ck = np.clip(raw, 0, 2**bits - 1)
    vk = ck * lsb
    m3, m20 = ck >= 3, ck >= 20
    p3 = np.polyfit(t[m3], np.log(vk[m3]), 1)
    p20 = np.polyfit(t[m20], np.log(vk[m20]), 1)
    p3w = np.polyfit(t[m3], np.log(vk[m3]), 1, w=vk[m3])
    mc[k, 0], mc[k, 1], mc[k, 2] = -1 / p3[0], -1 / p20[0], -1 / p3w[0]
    mc[k, 3], mc[k, 4] = nlls(t, vk)
    mc[k, 5] = nlls(t, raw * lsb)[0]             # the same record, not clipped
rel = (mc[:, [0, 1, 2, 3, 5]] / tau - 1) * 100       # per cent
bias, spread = rel.mean(axis=0), rel.std(axis=0)
se = spread / np.sqrt(M)                             # standard error of the mean
u_med = np.median(mc[:, 4]) / tau * 100
# END solve

put("ch03.fit.tau", tau, unit=r"\micro\second", scale=1e-6, digits=2)
put("ch03.fit.V", V0, unit=r"\volt", digits=2)
put("ch03.fit.FS", FS, unit=r"\volt", digits=2)
put("ch03.fit.bits", bits, fixed=0)
put("ch03.fit.dt", dt, unit=r"\micro\second", scale=1e-6, digits=1)
put("ch03.fit.n", n, fixed=0)
put("ch03.fit.lsb", lsb, unit=r"\milli\volt", scale=1e-3, digits=3)
put("ch03.fit.ngood", n_good, fixed=0)
put("ch03.fit.nall", n_all, fixed=0)
put("ch03.fit.good", tau_good, unit=r"\micro\second", scale=1e-6, digits=4, rtol=1e-8)
put("ch03.fit.all", tau_all, unit=r"\micro\second", scale=1e-6, digits=3, rtol=1e-8)
put("ch03.fit.area", tau_area, unit=r"\micro\second", scale=1e-6, digits=4, rtol=1e-8)
put("ch03.fit.errgood", abs(tau_good / tau - 1) * 100, unit=r"\percent", digits=2, rtol=1e-6)
put("ch03.fit.errall", abs(tau_all / tau - 1) * 100, unit=r"\percent", digits=2, rtol=1e-6)
put("ch03.fit.worse", abs(tau_all / tau - 1) / abs(tau_good / tau - 1), digits=2, rtol=1e-6)
put("ch03.fit.rmsq", 100 / np.sqrt(12) / 2, unit=r"\percent", digits=2)
put("ch03.fit.maxq", 100 * 0.5 / 2, unit=r"\percent", digits=2)
put("ch03.fit.errarea", abs(tau_area / tau - 1) * 100, unit=r"\percent", digits=2, rtol=1e-6)
check(abs(tau_good / tau - 1) < abs(tau_all / tau - 1),
      "ch03_wp3_lifetime: abs(tau_good / tau - 1) < abs(tau_all / tau - 1)")
check(mean_log > 0 and tau_all > tau,
      "ch03_wp3_lifetime: mean_log > 0 and tau_all > tau")
put("ch03.fit.none", n_one, fixed=0)
put("ch03.fit.nzero", n_zero, fixed=0)
put("ch03.fit.onelo", one_lo, digits=3, rtol=1e-8)
put("ch03.fit.onehi", one_hi, digits=3, rtol=1e-8)
put("ch03.fit.meanlog", mean_log, digits=2, rtol=1e-8)
put("ch03.fit.two", tau_two, unit=r"\micro\second", scale=1e-6, digits=4, rtol=1e-8)
put("ch03.fit.errtwo", abs(tau_two / tau - 1) * 100, unit=r"\percent", digits=2, rtol=1e-6)
put("ch03.fit.true14", 1.4, digits=2)
put("ch03.fit.err14", (1 - 1 / 1.4) * 100, unit=r"\percent", digits=2)
put("ch03.fit.ln14", np.log(1.4), digits=2)
put("ch03.fit.erroff", (tau_area_off - tau_area) / tau * 100, unit=r"\percent", digits=2, rtol=1e-6)
put("ch03.fit.errw", (tau_w / tau - 1) * 100, unit=r"\percent", digits=1, rtol=1e-5)
put("ch03.fit.etrap", e_trap, unit=r"\percent", digits=2, rtol=1e-5)
put("ch03.fit.ezero", e_zero, unit=r"\percent", digits=2, rtol=1e-5)
put("ch03.fit.enonzero", e_nonzero, unit=r"\percent", digits=2, rtol=1e-5)
put("ch03.fit.ev0", e_v0, unit=r"\percent", digits=2, rtol=1e-5)
put("ch03.fit.lsbv0", lsb / v[0] * 100, unit=r"\percent", digits=2, rtol=1e-8)
put("ch03.fit.nl", tau_nl, unit=r"\micro\second", scale=1e-6, digits=5, rtol=1e-7)
put("ch03.fit.unl", u_nl, unit=r"\micro\second", scale=1e-6, digits=1, rtol=1e-4)
put("ch03.fit.errnl", abs(tau_nl / tau - 1) * 100, unit=r"\percent", digits=2, rtol=1e-5)
put("ch03.fit.sigma", sigma, digits=1)
put("ch03.fit.M", M, fixed=0)
for j, key in enumerate(("three", "twenty", "wthree", "nlls", "noclip")):
    put(f"ch03.fit.bias{key}", bias[j], unit=r"\percent", digits=2, rtol=1e-3, atol=1e-3)
    put(f"ch03.fit.sd{key}", spread[j], unit=r"\percent", digits=2, rtol=1e-3)
    put(f"ch03.fit.se{key}", se[j], unit=r"\percent", digits=1, rtol=1e-3)
put("ch03.fit.umed", u_med, unit=r"\percent", digits=2, rtol=1e-3)
# the clipped nonlinear fit has a bias resolved by M records; without the
# clip it is consistent with zero (within 3 standard errors)
check(abs(bias[3]) > 5 * se[3] and abs(bias[4]) < 3 * se[4],
      "ch03_wp3_lifetime: abs(bias[3]) > 5 * se[3] and abs(bias[4]) < 3 * se[4]")
check(spread[3] < spread[1] and bias[0] > 3 and abs(bias[2]) < 0.1,
      "ch03_wp3_lifetime: spread[3] < spread[1] and bias[0] > 3 and abs(bias[2]) < 0.1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.2))
ax[0].plot(t * 1e6, v * 1e3, "k.", ms=2)
ax[0].set_xlabel(r"$t$ / $\mu$s"); ax[0].set_ylabel(r"$v$ / mV")
ax[0].set_title("(a) samples, linear axis", fontsize=8)
nz = code >= 1
ax[1].semilogy(t[nz] * 1e6, v[nz] * 1e3, "k.", ms=2, label="samples")
ax[1].semilogy(t * 1e6, V0 * np.exp(-t / tau) * 1e3, color="0.5", lw=0.8, label="true decay")
ax[1].axhline(20 * lsb * 1e3, color="0.3", ls=":", lw=0.8)
ax[1].text(100, 20 * lsb * 1e3 * 1.25, "20 LSB", fontsize=7)
ax[1].set_xlabel(r"$t$ / $\mu$s"); ax[1].set_ylabel(r"$v$ / mV")
ax[1].set_title("(b) the same, log axis", fontsize=8)
ax[1].legend(frameon=False, fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(figure_path("ch03_lifetime.pdf"))
