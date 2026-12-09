"""Section 2.2 -- What a computer does with a number: machine epsilon and cancellation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import numpy as np
from bookio import put, check

# BEGIN fp
eps = np.finfo(float).eps                 # gap between 1 and the next double
sum_err = (0.1 + 0.2) - 0.3               # exact answer: 0

x = 1e-8                                  # a small angle, rad
naive = (1.0 - np.cos(x)) / x**2          # exact limit 1/2; 1 - cos x cancels
stable = 2.0 * np.sin(x / 2.0)**2 / x**2  # same formula without the subtraction
# END fp

put("ch02.fp.eps", eps, digits=3)
put("ch02.fp.sumerr", sum_err, digits=3)
put("ch02.fp.x", x, digits=1)
put("ch02.fp.naive", naive, fixed=1)
put("ch02.fp.stable", stable, digits=6)
# exact zero is the point here: every digit has cancelled
check(naive == 0.0 and abs(stable - 0.5) < 1e-12, "ch02_floating_point.py: naive == 0.0 and abs(stable - 0.5) < 1e-12")
