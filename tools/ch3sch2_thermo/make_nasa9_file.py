"""Fit the two-range NASA-9 file of CH3SCH2 (methylthiomethyl radical) to a tabulated Hf298, S298 and Cp(T).

Usage: python make_nasa9_file.py <out file>
The raw Burcat table has no CH3SCH2 entry, so the table is the RMG-database `SulfurLibrary` entry `CH3SCH2j` (CBS-QB3
with hindered-rotor corrections; structure CH3-S-CH2). Cp is carried beyond the table's 300-1500 K by a Wilhoit
polynomial (Cp -> 4 R at T -> 0 and the classical limit at T -> infinity), then fitted as Cp/R = a3 + a4 T + ... +
a7 T^4 on 200-1000 K and on 1000-6000 K, with Cp continuous at 1000 K. The integration constants give the table's
Hf298 and S298 and make H and S continuous at 1000 K. The file takes the per-species layout the readers use.
"""

import sys
from pathlib import Path

import numpy as np

R_CAL = 1.98720425864083  # gas constant, cal mol^-1 K^-1
T_REF_K = 298.15
T_BRANCH_K = 1000.0  # the readers switch coefficient sets here
T_MIN_K, T_MAX_K = 200.0, 6000.0  # range of the two sets
N_FIT_LO, N_FIT_HI = 161, 501  # points of the two least-squares fits, 5 K and 10 K apart

# RMG-database input/thermo/libraries/SulfurLibrary.py, entry CH3SCH2j.
HF298_KCAL = 33.53  # kcal mol^-1
S298_CAL = 71.55  # cal mol^-1 K^-1
TABLE_T_K = np.array([300.0, 400.0, 500.0, 600.0, 800.0, 1000.0, 1500.0])
TABLE_CP_CAL = np.array([17.66, 20.57, 23.11, 25.26, 28.69, 31.32, 35.56])  # cal mol^-1 K^-1
N_ATOMS = 8
N_ROTORS = 2  # internal rotors: each counts R/2 in the classical limit, not R

CP_ZERO_R = 4.0  # Cp/R of a non-linear molecule at T -> 0
WILHOIT_B_K = np.arange(300.0, 3000.0, 10.0)  # scanned scale temperatures
COMMENT = (
    f"C2H5S CH3SCH2* methylthiomethyl radical  HF298={HF298_KCAL:.2f} kcal  RMG SulfurLibrary (CBS-QB3) 300-1500 K,"
    " extrapolated 200-6000 K"
)


def wilhoit_cp_over_r(T: np.ndarray) -> np.ndarray:
    """Cp/R at T (K) from the Wilhoit polynomial that best fits the table, over the scanned scale temperatures."""
    cp_inf = CP_ZERO_R + (3 * N_ATOMS - 6 - N_ROTORS) + 0.5 * N_ROTORS
    target = TABLE_CP_CAL / R_CAL

    def terms(temp: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
        y = temp / (temp + scale)
        base = CP_ZERO_R + (cp_inf - CP_ZERO_R) * y**2
        return base, np.stack([(cp_inf - CP_ZERO_R) * y**2 * (y - 1.0) * y**k for k in range(4)], axis=1)

    fits = []
    for scale in WILHOIT_B_K:
        base, cols = terms(TABLE_T_K, scale)
        coef, *_ = np.linalg.lstsq(cols, target - base, rcond=None)
        fits.append((float(np.sqrt(np.mean((base + cols @ coef - target) ** 2))), scale, coef))
    _, scale, coef = min(fits, key=lambda fit: fit[0])
    base, cols = terms(np.asarray(T, dtype=float), scale)
    return base + cols @ coef


def h_over_rt(a: np.ndarray, b1: float, T: float) -> float:
    """NASA-9 H/(R T) for coefficients a[0:7] and integration constant b1."""
    return (
        -a[0] / T**2
        + a[1] * np.log(T) / T
        + a[2]
        + a[3] * T / 2
        + a[4] * T**2 / 3
        + a[5] * T**3 / 4
        + a[6] * T**4 / 5
        + b1 / T
    )


def s_over_r(a: np.ndarray, b2: float, T: float) -> float:
    """NASA-9 S/R for coefficients a[0:7] and integration constant b2."""
    return (
        -a[0] / T**2 / 2
        - a[1] / T
        + a[2] * np.log(T)
        + a[3] * T
        + a[4] * T**2 / 2
        + a[5] * T**3 / 3
        + a[6] * T**4 / 4
        + b2
    )


def cp_over_r(a: np.ndarray, T: float) -> float:
    """NASA-9 Cp/R for coefficients a[0:7]."""
    return a[0] / T**2 + a[1] / T + a[2] + a[3] * T + a[4] * T**2 + a[5] * T**3 + a[6] * T**4


def fit_nasa9() -> np.ndarray:
    """Return the two coefficient sets, shape [2, 10]: a1..a7, an unused zero, b1, b2; low range first."""
    # Low range, in x = T / T_BRANCH_K for conditioning: Cp/R = c0 + c1 x + ... + c4 x^4.
    t_lo = np.linspace(T_MIN_K, T_BRANCH_K, N_FIT_LO)
    c_lo, *_ = np.linalg.lstsq(
        np.stack([(t_lo / T_BRANCH_K) ** k for k in range(5)], axis=1), wilhoit_cp_over_r(t_lo), rcond=None
    )
    cp_join = float(c_lo.sum())
    # High range: the same form, pinned to the low range's Cp at the branch (x = 1 there).
    t_hi = np.linspace(T_BRANCH_K, T_MAX_K, N_FIT_HI)
    x = t_hi / T_BRANCH_K
    d, *_ = np.linalg.lstsq(
        np.stack([x**k - 1.0 for k in range(1, 5)], axis=1), wilhoit_cp_over_r(t_hi) - cp_join, rcond=None
    )
    c_hi = np.concatenate([[cp_join - d.sum()], d])
    a_lo = np.concatenate([[0.0, 0.0], c_lo / T_BRANCH_K ** np.arange(5)])
    a_hi = np.concatenate([[0.0, 0.0], c_hi / T_BRANCH_K ** np.arange(5)])
    b_lo = (
        HF298_KCAL * 1000.0 / R_CAL - T_REF_K * h_over_rt(a_lo, 0.0, T_REF_K),
        S298_CAL / R_CAL - s_over_r(a_lo, 0.0, T_REF_K),
    )
    b_hi = (
        T_BRANCH_K * (h_over_rt(a_lo, b_lo[0], T_BRANCH_K) - h_over_rt(a_hi, 0.0, T_BRANCH_K)),
        s_over_r(a_lo, b_lo[1], T_BRANCH_K) - s_over_r(a_hi, 0.0, T_BRANCH_K),
    )
    return np.stack([np.concatenate([a_lo, [0.0], b_lo]), np.concatenate([a_hi, [0.0], b_hi])])


def main() -> None:
    """Write the file and print how well it returns the table."""
    out = Path(sys.argv[1])
    sets = fit_nasa9()
    rows = []
    for c in sets:
        for half in (c[:5], c[5:]):
            rows.append(f"{half[0]: .9E}" + "".join(f" {v:.9E}" for v in half[1:]))
    out.write_text("\n".join(rows) + f"\n# {COMMENT}\n")

    lo, hi = sets
    cp_err = max(
        abs(cp_over_r(lo if T < T_BRANCH_K else hi, T) * R_CAL - cp)
        for T, cp in zip(TABLE_T_K, TABLE_CP_CAL, strict=True)
    )
    hf298 = h_over_rt(lo, lo[8], T_REF_K) * R_CAL * T_REF_K / 1000.0
    s298 = s_over_r(lo, lo[9], T_REF_K) * R_CAL
    print(f"{out.name}: Hf298 {hf298:.3f} kcal/mol, S298 {s298:.3f} cal/mol/K, max |Cp - table| {cp_err:.3f} cal/mol/K")
    jumps = (
        cp_over_r(hi, T_BRANCH_K) - cp_over_r(lo, T_BRANCH_K),
        h_over_rt(hi, hi[8], T_BRANCH_K) - h_over_rt(lo, lo[8], T_BRANCH_K),
        s_over_r(hi, hi[9], T_BRANCH_K) - s_over_r(lo, lo[9], T_BRANCH_K),
    )
    print(f"jump at {T_BRANCH_K:.0f} K in Cp/R, H/RT, S/R: " + ", ".join(f"{j:+.1e}" for j in jumps))


if __name__ == "__main__":
    main()
