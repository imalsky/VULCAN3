"""The wavelength grid that resolves SH photolysis, `dbin_12trans` 360 nm (docs/settings.md, "Photolysis grid")."""

from __future__ import annotations

import pytest

from vulcan3 import photo_setup
from vulcan3._paths import resolve_data_path
from vulcan3._stellar_flux import read_sflux_binned
from vulcan3.config import load_config

SPAN_NM = (150.0, 654.0)  # below 150 nm SH absorbs little; 654 nm is the default networks' highest threshold


def _sh_rate(fine_to_nm: float, dbin1: float, dbin2: float) -> float:
    """Return SH's photodissociation rate at the top of the W39b column, from the solver's own bins, table and flux."""
    cfg = load_config("W39b", dbin1=dbin1, dbin2=dbin2, dbin_12trans=fine_to_nm)
    bins = photo_setup._make_bins(*SPAN_NM, dbin1, dbin2, fine_to_nm)
    flux = read_sflux_binned(cfg, bins)
    table = photo_setup._read_table(
        str(resolve_data_path(cfg.cross_folder)) + "/SH/SH_cross.csv", ["lambda", "cross", "disso", "ion"]
    )
    rate = photo_setup._interp_zero_extrap(table["lambda"], table["disso"], bins) * flux["sflux_top"] * bins
    i = flux["sflux_din12_indx"]
    return float(sum((r.sum() - 0.5 * (r[0] + r[-1])) * d for r, d in ((rate[:i], dbin1), (rate[i:], dbin2))))


def test_fine_bins_to_360_nm_resolve_the_sh_lines():
    """SH's lines at 315-345 nm are narrower than 2 nm: fine bins that end at 240 nm put its rate 1.5 times too high."""
    truth = _sh_rate(400.0, 0.02, 0.1)
    assert _sh_rate(360.0, 0.1, 2.0) == pytest.approx(truth, rel=0.01)
    assert _sh_rate(240.0, 0.1, 2.0) > 1.4 * truth  # the grid of VULCAN 2, kept by the shipped cases
