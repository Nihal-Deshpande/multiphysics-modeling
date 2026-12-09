"""Section 3.3 -- Figures of merit of a first-order system (rise, settling, bandwidth)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import check, put

# BEGIN solve
# all in units of tau and of the input size
t10, t90 = np.log(1 / 0.9), np.log(1 / 0.1)        # step reaches 10 % and 90 %
rise = t90 - t10                                   # 10-90 % rise time / tau = ln 9
t_bw = rise / (2 * np.pi)                          # rise time x bandwidth
settle = {p: np.log(100 / p) for p in (5, 2, 1, 0.1)}   # settling to within p %
ramp_lag = 1.0                                     # steady lag of a ramp / (rate tau)
pulse = {w: 1 - np.exp(-w) for w in (0.5, 1, 2, 5)}     # peak for a pulse of width w tau
p63 = 1 - np.exp(-1)                               # share covered after one tau
db3 = 20 * np.log10(1 / np.sqrt(2))                # gain at the corner, dB
db_dec = 20 * np.log10(1 / np.sqrt(1 + 100.0**2)) - 20 * np.log10(1 / np.sqrt(1 + 10.0**2))
# two equal first-order stages: y = 1 - (1 + s) e^{-s}; 10-90 % by bisection
def cross2(lev):
    a, b = 0.0, 20.0
    for _ in range(200):
        m = (a + b) / 2
        a, b = (m, b) if 1 - (1 + m) * np.exp(-m) < lev else (a, m)
    return (a + b) / 2
rise2 = cross2(0.9) - cross2(0.1)
w3_2 = np.sqrt(np.sqrt(2) - 1)                    # |H| = 1/sqrt 2 for 1/(1 + j w tau)^2
t_bw2 = rise2 * w3_2 / (2 * np.pi)
# 100 MHz channel: rise time from the 0.35 rule
tr100 = t_bw / 100e6
# END solve

put("ch03.resp.rise", rise, digits=4)
put("ch03.resp.tbw", t_bw, digits=3)
for p, s in settle.items():
    put(f"ch03.resp.settle{str(p).replace('.', '')}", s, digits=3)
for w, v in pulse.items():
    put(f"ch03.resp.pulse{str(w).replace('.', '')}", v, digits=3)
put("ch03.resp.p63", p63 * 100, unit=r"\percent", digits=3)
put("ch03.resp.db3", db3, unit=r"\deci\bel", digits=3)
put("ch03.resp.dbdec", db_dec, unit=r"\deci\bel", digits=3)
put("ch03.resp.tbwtwo", t_bw2, digits=3, rtol=1e-8)
put("ch03.resp.tr100", tr100, unit=r"\nano\second", scale=1e-9, digits=2)
put("ch03.resp.bw100", 100e6, unit=r"\mega\hertz", scale=1e6, digits=3)
check(abs(rise - np.log(9)) < 1e-14,
      "ch03_responses: abs(rise - np.log(9)) < 1e-14")

