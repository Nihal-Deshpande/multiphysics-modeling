"""Every material value or constant typed into a chapter script must equal a
cited row of data/materials.tsv (printed in the appendix with its source).

Each entry names a script, a regular expression whose groups capture the
literal values in the order they are written, and for each group the row
(material, property, condition text) and the factor from the table's unit
to the SI unit used by the script. A value changed in a script without the
table (or the other way round) fails this test.

PENDING lists the literals that a script held before the sourced Round-2
values of the table were adopted (emissivities, water at 70 degC, engine oil,
steel, eggshell). While a script still holds exactly those literals, its case
is skipped with a note, not passed; once the script changes, the case is
checked like every other.
"""
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NUM = r"([0-9][0-9.]*(?:e[+-]?[0-9]+)?)"


def table():
    rows = []
    for line in (ROOT / "data" / "materials.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            g, mat, prop, sym, val, unit, cond, src = line.split("\t")
            rows.append((mat, prop, cond, val))
    return rows


def lookup(mat, prop, cond):
    hits = [float(v) for m, p, c, v in table()
            if m == mat and p == prop and cond in c and ".." not in v]
    if len(hits) != 1:
        pytest.fail(f"{mat} / {prop} / {cond}: {len(hits)} rows")
    return hits[0]


SI, K300 = "", r"{300}"
CM, CM2 = 1e2, 1e-4                      # 1/cm -> 1/m, cm^2 -> m^2
CASES = [
    ("ch01/ch01_pde_types.py", rf"k, rho, c_p = {NUM}, {NUM}, {NUM}",
     [("Silicon", "thermal conductivity", K300, 1), ("Silicon", "density", K300, 1),
      ("Silicon", "specific heat capacity", K300, 1)]),
    ("ch01/ch01_wp3_glass_absorption.py", rf"rho = {NUM}",
     [("Soda-lime glass (plate)", "density", K300, 1)]),
    ("ch01/ch01_wp3_glass_absorption.py", rf"c_p = {NUM}",
     [("Soda-lime glass (plate)", "specific heat capacity", K300, 1)]),
    ("ch01/ch01_wp4_photoconductor.py", rf"alpha_tab = np.array\(\[{NUM}, {NUM}\]\)",
     [("Silicon", "absorption coefficient", "{1060}", CM),
      ("Silicon", "absorption coefficient", "{1070}", CM)]),
    ("ch01/ch01_wp4_photoconductor.py", rf"n_tab = np.array\(\[{NUM}, {NUM}\]\)",
     [("Silicon", "refractive index", "{1060}", 1), ("Silicon", "refractive index", "{1070}", 1)]),
    ("ch01/ch01_wp4_photoconductor.py", rf"mu_n = {NUM}",
     [("Silicon", "electron mobility (undoped, upper limit)", K300, CM2)]),
    ("ch01/ch01_wp4_photoconductor.py", rf"mu_p = {NUM}",
     [("Silicon", "hole mobility (undoped, upper limit)", K300, CM2)]),
    ("ch01/ch01_wp4_photoconductor.py", rf"E_g = {NUM}", [("Silicon", "band gap", K300, 1)]),
    ("ch01/ch01_wp4_photoconductor.py", rf"h_P = {NUM}", [("--", "Planck constant", "exact", 1)]),
    ("ch01/ch01_wp4_photoconductor.py", rf"\ne = {NUM}", [("--", "elementary charge", "exact", 1)]),
    ("ch01/ch01_wp4_photoconductor.py", rf"k_B = {NUM}", [("--", "Boltzmann constant", "exact", 1)]),
    ("ch01/ch01_wp4_photoconductor.py", rf"c_0 = {NUM}", [("--", "speed of light in vacuum", "exact", 1)]),
    ("ch01/fdtd1d.py", rf"EPS_0 = {NUM}", [("--", "vacuum permittivity", "measured", 1)]),
    ("ch01/ch01_wp6_mug_radiation.py", rf"sigma = {NUM}",
     [("--", "Stefan--Boltzmann constant", "exact", 1)]),
    ("ch02/ch02_bc_heater.py", rf"k = {NUM}",
     [("Aluminium oxide (polycrystalline)", "thermal conductivity", K300, 1)]),
    ("ch02/ch02_wp8_heat.py", rf"k, rho, c_p = {NUM}, {NUM}, {NUM}",
     [("Borosilicate glass", "thermal conductivity", K300, 1), ("Borosilicate glass", "density", K300, 1),
      ("Borosilicate glass", "specific heat capacity", K300, 1)]),
    ("ch02/ch02_wp4_fields.py", rf"eps_0 = {NUM}", [("--", "vacuum permittivity", "measured", 1)]),
    ("ch02/ch02_wp4_fields.py", rf"mu_n = {NUM}",
     [("Silicon", "electron mobility (undoped, upper limit)", K300, CM2)]),
    ("ch02/ch02_coax.py", rf"EPS_0 = {NUM}", [("--", "vacuum permittivity", "measured", 1)]),
    ("ch03/ch03_wp4_quench.py", rf"rho = {NUM}", [("Carbon steel (AISI 1010)", "density", K300, 1)]),
    ("ch03/ch03_wp4_quench.py", rf"c_tab = np.array\(\[{NUM}, {NUM}, {NUM}\]\)",
     [("Carbon steel (AISI 1010)", "specific heat capacity", K300, 1),
      ("Carbon steel (AISI 1010)", "specific heat capacity", "{400}", 1),
      ("Carbon steel (AISI 1010)", "specific heat capacity", "{600}", 1)]),
    ("ch03/ch03_wp4_quench.py", rf"k_tab = np.array\(\[{NUM}, {NUM}, {NUM}\]\)",
     [("Carbon steel (AISI 1010)", "thermal conductivity", K300, 1),
      ("Carbon steel (AISI 1010)", "thermal conductivity", "{400}", 1),
      ("Carbon steel (AISI 1010)", "thermal conductivity", "{600}", 1)]),
    ("ch03/ch03_lumped.py", rf"rho_si = {NUM}", [("Silicon", "density", K300, 1)]),
    ("ch03/ch03_lumped.py", rf"k_si_tab, c_si_tab = np.array\(\[{NUM}, {NUM}\]\), np.array\(\[{NUM}, {NUM}\]\)",
     [("Silicon", "thermal conductivity", "{1200}", 1), ("Silicon", "thermal conductivity", "{1500}", 1),
      ("Silicon", "specific heat capacity", "{1200}", 1), ("Silicon", "specific heat capacity", "{1500}", 1)]),
    ("ch03/ch03_wp6_sensor_lag.py", rf"rho, c, k = {NUM}, {NUM}, {NUM}",
     [("Borosilicate glass", "density", K300, 1), ("Borosilicate glass", "specific heat capacity", K300, 1),
      ("Borosilicate glass", "thermal conductivity", K300, 1)]),
    ("ch03/ch03_wp5_egg.py", rf"k, rho, c = {NUM}, {NUM}, {NUM}",
     [("Water (saturated liquid)", "thermal conductivity", K300, 1),
      ("Water (saturated liquid)", "density", K300, 1),
      ("Water (saturated liquid)", "specific heat capacity", K300, 1)]),
    ("ch03/ch03_wp2_photodiode.py", rf"v_sat = {NUM}",
     [("Silicon", "electron saturation drift velocity", K300, 1e-2)]),
    ("ch03/ch03_wp2_photodiode.py", rf"alpha_abs = {NUM}",
     [("Silicon", "absorption coefficient", "{850}", CM)]),
    ("ch03/ch03_wp7_diffusion.py", rf"mu_n = {NUM}",
     [("Silicon", "electron mobility (undoped, upper limit)", K300, CM2)]),
    ("ch03/ch03_wp7_diffusion.py", rf"n_i = {NUM}",
     [("Silicon", "intrinsic carrier density", K300, 1e6)]),
    ("ch03/ch03_exercises.py", rf"rho20, alpha20 = {NUM}, {NUM}",
     [("Copper (annealed)", "resistivity", "20", 1),
      ("Copper (annealed)", "temperature coefficient of resistance", "20", 1)]),
    ("ch03/ch03_exercises.py", rf"C11 = {NUM} \* {NUM}",
     [("Copper (pure)", "density", K300, 1), ("Copper (pure)", "specific heat capacity", K300, 1)]),
    ("ch03/ch03_exercises.py", rf"N7, d7, rho7, h7 = [0-9]+, [0-9.e-]+, {NUM}",
     [("Carbon steel (AISI 1010)", "density", K300, 1)]),
    # sourced in Round 2 (Appendix B): emissivities, dielectric, water, oil, steel
    ("ch01/ch01_wp6_mug_radiation.py", rf"\neps = {NUM}", [("Porcelain", "glazed", K300, 1)]),
    ("ch01/ch01_exercises.py", rf"hc15, eps15, eps15b, Tinf15, Ts15 = [0-9.]+, {NUM}",
     [("Porcelain", "glazed", K300, 1)]),
    ("ch01/ch01_wp2_mug_cooling.py", rf"\nc_p = {NUM}",
     [("Water (saturated liquid)", "specific heat capacity", "{70}", 1)]),
    ("ch01/ch01_wp6_mug_radiation.py", rf"m, c_p, A = [0-9.]+, {NUM}",
     [("Water (saturated liquid)", "specific heat capacity", "{70}", 1)]),
    ("ch02/ch02_exercises.py", rf"m, c_p, h, A, T_0, T_inf = [0-9.]+, {NUM}",
     [("Water (saturated liquid)", "specific heat capacity", "{70}", 1)]),
    ("ch01/ch01_pde_types.py", rf"c_0, eps_r = [0-9.]+, {NUM}",
     [("Polyethylene", "relative permittivity", "{10}", 1)]),
    ("ch02/ch02_coax.py", rf"\neps_r = {NUM}", [("Polyethylene", "relative permittivity", "{10}", 1)]),
    ("ch03/ch03_lumped.py", rf"E_st, rho_st, L_br = {NUM}, {NUM}",
     [("Structural steel", "Young's modulus", "design", 1e9),
      ("Plain carbon steel", "density", K300, 1)]),
    ("ch03/ch03_lumped.py", rf"eps_w, s_w = {NUM}", [("Silicon", "lightly doped", "650", 1)]),
    ("ch03/ch03_wp5_egg.py", rf"\neps = {NUM}", [("Eggshell", "fowl, including hen", "--", 1)]),
    ("ch03/ch03_exercises.py", rf"rho_oil, c_oil, V_oil = {NUM}, {NUM}",
     [("Engine oil (unused)", "density", "{40}", 1),
      ("Engine oil (unused)", "specific heat capacity", "{40}", 1)]),
]

# literals before the Round-2 sources were adopted (see the module docstring)
PENDING = {
}


@pytest.mark.parametrize("script, pattern, rows", CASES, ids=[c[0] for c in CASES])
def test_value_matches_cited_table(script, pattern, rows):
    src = (ROOT / "code" / script).read_text(encoding="utf-8")
    m = re.search(pattern, src)
    if not m:
        pytest.fail(f"{script}: pattern {pattern!r} not found")
    if (script, m.groups()) in PENDING:
        pytest.skip(f"{script}: {m.groups()} awaits the sourced value of Appendix B")
    for literal, (mat, prop, cond, factor) in zip(m.groups(), rows):
        expected = lookup(mat, prop, cond) * factor
        if not math.isclose(float(literal), expected, rel_tol=1e-12):
            pytest.fail(f"{script}: {literal} differs from {mat} / {prop} ({cond}) = {expected!r}")


def test_copper_melting_point():
    src = (ROOT / "code" / "ch03" / "ch03_exercises.py").read_text(encoding="utf-8")
    t_m = float(re.search(r"Tm = [^\n]*?, ([0-9.]+)\n", src).group(1))   # degC in the script
    expected = lookup("Copper (pure)", "melting point", "--")
    if abs(t_m + 273.15 - expected) > 0.5:
        pytest.fail(f"copper melting point {t_m} degC differs from the table ({expected} K)")


def test_polished_aluminium_emissivity_within_cited_range():
    src = (ROOT / "code" / "ch01" / "ch01_exercises.py").read_text(encoding="utf-8")
    eps = float(re.search(rf"hc15, eps15, eps15b, Tinf15, Ts15 = [0-9.]+, [0-9.]+, {NUM}", src).group(1))
    lo, hi = next(v for m, p, c, v in table() if m == "Aluminium" and p == "polished").split("..")
    if not float(lo) <= eps <= float(hi):
        pytest.fail(f"Ex 1.15 polished aluminium eps = {eps} outside the cited range {lo}..{hi}")
