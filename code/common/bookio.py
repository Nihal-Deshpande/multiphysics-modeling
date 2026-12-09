"""Record numbers that will appear in the book.

Every number printed in the manuscript is written by a script through
``put``.  The build (tools/build_numbers.py) runs the Python script and its
MATLAB/Octave twin, checks that both report the same keys and values, and
turns the Python record into LaTeX macros.

Only Python carries the formatting (unit, scale, significant digits); the
MATLAB/Octave twin reports the raw SI value under the same key.

How the two languages are compared (one of three modes per key):
  value   |a - b| <= max(rtol |a|, atol)            (default, rtol = 1e-9)
  bound   |a| <= bound and |b| <= bound; the book prints the bound, not the
          value, because the digits of a roundoff residual depend on the
          machine (write "below \\bq{key}" in the text)
  order   same sign and |log10(a/b)| <= 0.5: an order-of-magnitude estimate,
          for values that only one language computes to its last digit

Checks that the text describes are written with check(), not with assert:
Python removes assert statements when it runs with -O or PYTHONOPTIMIZE.
"""
import json
import os

_RESULTS = os.environ.get("BOOK_RESULTS")  # set by the build; None = print only


class CheckFailed(RuntimeError):
    """A check described in the text does not hold."""


def check(condition, message):
    """Stop the script if a check described in the text does not hold.

    Unlike assert, this runs whatever the Python optimisation level.
    """
    if not condition:
        raise CheckFailed(message)


def put(key, value, unit="", scale=1.0, digits=3, rtol=1e-9, atol=0.0,
        fixed=None, bound=None, order=False):
    """Record one number.

    key    : 'ch01.rc.tau' style, lower case, dots between parts
    value  : the raw value in SI units (float or int)
    unit   : siunitx unit for the printed value, e.g. r'\\milli\\second'
    scale  : printed value = value / scale (1e-3 for milli, 3600 for hours)
    digits : significant digits in print (ignored if fixed is given)
    fixed  : number of decimals to print instead of significant digits
    rtol   : allowed relative difference to the MATLAB/Octave value
    atol   : allowed absolute difference (use for residuals near zero)
    bound  : a roundoff residual: both languages must stay below this bound,
             and the book prints the bound (formatted like the value)
    order  : an order-of-magnitude estimate: compared on a log scale
    """
    value = float(value)
    if bound is not None:
        check(abs(value) <= bound, f"{key}: {value!r} exceeds its bound {bound!r}")
    rec = dict(key=key, value=value, unit=unit, scale=scale,
               digits=digits, fixed=fixed, rtol=rtol, atol=atol,
               bound=None if bound is None else float(bound), order=bool(order))
    print(f"{key:32s} {value:.10g}")
    if _RESULTS:
        with open(_RESULTS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def figure_path(name):
    """Where a script should save a figure (PDF) for the manuscript."""
    root = os.environ.get("BOOK_FIGURES", ".")
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, name)
