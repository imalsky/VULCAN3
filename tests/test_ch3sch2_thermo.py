"""The vendored CH3SCH2 thermodynamics describe the methylthiomethyl radical (notes "Parity ledger").

Upstream's file holds the ethylthiyl isomer CH3CH2S, about 10 kcal/mol more stable. The file here is fitted to a
tabulated Hf298, S298 and Cp(T) (tools/ch3sch2_thermo/make_nasa9_file.py), so it must return that table, and with the
neighbouring files it must give the measured C-H bond enthalpy of dimethyl sulfide, which the fit never saw.
"""

from __future__ import annotations

import numpy as np

THERMO_DIR = "thermo"
R_CAL = 1.98720425864083  # gas constant, cal mol^-1 K^-1
T_REF_K = 298.15

# RMG-database SulfurLibrary, entry CH3SCH2j (the source of the fit).
HF298_KCAL = 33.53
S298_CAL = 71.55
TABLE_T_K = (300.0, 400.0, 500.0, 600.0, 800.0, 1000.0, 1500.0)
TABLE_CP_CAL = (17.66, 20.57, 23.11, 25.26, 28.69, 31.32, 35.56)
CP_FIT_TOL_CAL = 0.2  # the fit's largest table residual is 0.145 cal/mol/K

# D298(CH3SCH2-H), kcal/mol, measured: Jefferson, Nicovich & Wine (NASA NTRS 19980015258).
BOND_ENTHALPY_KCAL = 93.7
BOND_ENTHALPY_ERR_KCAL = 1.4


def _cp_h(a: np.ndarray, T: float) -> tuple[float, float]:
    """Cp (cal/mol/K) and H (kcal/mol) at T from one NASA-9 set."""
    cp = a[0] / T**2 + a[1] / T + a[2] + a[3] * T + a[4] * T**2 + a[5] * T**3 + a[6] * T**4
    h_rt = (
        -a[0] / T**2 + a[1] * np.log(T) / T + a[2] + a[3] * T / 2 + a[4] * T**2 / 3 + a[5] * T**3 / 4
        + a[6] * T**4 / 5 + a[8] / T
    )  # fmt: skip
    return cp * R_CAL, h_rt * R_CAL * T / 1000.0


def test_ch3sch2_file_is_the_methylthiomethyl_radical():
    import jax.numpy as jnp

    from vulcan3 import rates_jax
    from vulcan3.gibbs import load_nasa9

    species = ("CH3SCH2", "H", "CH3SCH3")
    coeffs, present = load_nasa9(species, THERMO_DIR)
    assert present.all()
    radical, atom, dms = coeffs

    # The source table: Hf298 directly, S298 through the package's own Gibbs energy.
    hf298 = _cp_h(radical[0], T_REF_K)[1]
    g_rt = float(rates_jax.gibbs_sp_vector(coeffs, jnp.asarray([T_REF_K]))[0, 0])
    s298 = (hf298 * 1000.0 - g_rt * R_CAL * T_REF_K) / T_REF_K
    assert abs(hf298 - HF298_KCAL) < 0.005
    assert abs(s298 - S298_CAL) < 0.005
    for T, cp in zip(TABLE_T_K, TABLE_CP_CAL, strict=True):
        assert abs(_cp_h(radical[0] if T < 1000.0 else radical[1], T)[0] - cp) < CP_FIT_TOL_CAL

    # The two sets join at 1000 K.
    lo, hi = _cp_h(radical[0], 1000.0), _cp_h(radical[1], 1000.0)
    assert abs(hi[0] - lo[0]) < 1e-6
    assert abs(hi[1] - lo[1]) < 1e-6

    # An answer the fit never saw: CH3SCH3 -> CH3SCH2 + H at 298 K.
    bond = hf298 + _cp_h(atom[0], T_REF_K)[1] - _cp_h(dms[0], T_REF_K)[1]
    assert abs(bond - BOND_ENTHALPY_KCAL) < BOND_ENTHALPY_ERR_KCAL
