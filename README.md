# Multiphysics modeling: code for Volume 1

Python and GNU Octave code for Volume 1 (ODEs, lumped models and networks)
of a book on multiphysics simulation for engineers. Every worked problem and
exercise is solved twice, once in Python and once in Octave/MATLAB, and the
two versions are written to give the same numbers.

Chapters 1 to 3 are here so far. MATLAB is expected to run the `.m` files
unchanged, but it has not been checked yet.

## Layout

```
code/common/   bookio.py (put, check), book_put.m, book_check.m:
               print a named result, stop on a failed check
code/chNN/     chNN_*.py and chNN_*.m twins for chapter NN, solver
               kernels, and pytest tests (test_*.py)
data/          materials.tsv: material data with a source for every row
```

## Running

Python 3.13 with the packages in `requirements.txt` (lower bounds in
`requirements-min.txt`):

```
python -m pip install -r requirements.txt
python code/ch01/ch01_wp1_rc_charging.py
python -m pytest
```

GNU Octave (8.4 or newer), from the repository root:

```
octave --no-gui --eval "addpath('code/common'); run('code/ch01/ch01_wp1_rc_charging.m')"
```

Each script prints its results as `name value` lines. Scripts that draw a
figure save it as a PDF in the folder named by the `BOOK_FIGURES`
environment variable (the current folder by default).

## Licence

MIT, see `LICENSE`.
