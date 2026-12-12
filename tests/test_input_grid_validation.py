"""Input-grid contracts: every vendored stellar spectrum loads, and malformed inputs fail loud.

Upstream accepts duplicate wavelengths (sflux-epseri.txt keeps 20).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from vulcan3._paths import PACKAGE_ROOT
from vulcan3.atm_setup import read_sflux_binned
from vulcan3.photo_setup import _make_bins

_SFLUX_FILES = sorted(p.name for p in (PACKAGE_ROOT / "atm/stellar_flux").glob("sflux-*.txt"))


@pytest.mark.parametrize("name", _SFLUX_FILES)
def test_every_vendored_stellar_spectrum_loads(name):
    """The production loader takes each file on a bin grid across its range and gives a finite, positive flux."""
    from vulcan3.config import default_config

    cfg = default_config()
    rel = f"atm/stellar_flux/{name}"
    wavelength = np.genfromtxt(PACKAGE_ROOT / rel, skip_header=1, usecols=0)
    assert np.all(np.diff(wavelength) >= 0.0)
    bins = _make_bins(wavelength[0], wavelength[-1], cfg.dbin1, cfg.dbin2, cfg.dbin_12trans)
    out = read_sflux_binned(SimpleNamespace(**{**vars(cfg), "sflux_file": rel}), bins)
    assert np.all(np.isfinite(out["sflux_top"]))
    assert np.all(out["sflux_top"] >= 0.0)
    assert np.any(out["sflux_top"] > 0.0)


def _sflux(*rows):
    return np.array(list(rows), dtype=[("lambda", float), ("flux", float)])


_CFG = SimpleNamespace(
    dbin1=1.0,
    dbin2=2.0,
    dbin_12trans=4.0,
    r_star=1.0,
    orbit_radius=1.0,
    sflux_file="synthetic",
)


@pytest.mark.parametrize(
    "call",
    [
        # transition outside / on the edge of the bin interval
        lambda: _make_bins(1.0, 10.0, 0.1, 1.0, 1.0),
        lambda: _make_bins(1.0, 10.0, 0.1, 1.0, 11.0),
        # decreasing wavelength column
        lambda: read_sflux_binned(
            _CFG,
            np.array([2.0, 3.0, 4.0, 6.0, 8.0]),
            _sflux((1.0, 1.0), (5.0, 1.0), (4.0, 1.0), (9.0, 1.0)),
        ),
        # bins wholly above or wholly below the file
        lambda: read_sflux_binned(_CFG, np.array([2.0, 3.0, 4.0, 6.0, 8.0]), _sflux((0.1, 1.0), (1.0, 1.0))),
        lambda: read_sflux_binned(_CFG, np.array([2.0, 3.0, 4.0, 6.0, 8.0]), _sflux((10.0, 1.0), (20.0, 1.0))),
        # grid without the dbin_12trans node
        lambda: read_sflux_binned(
            _CFG,
            np.array([2.0, 3.0, 5.0, 7.0, 8.0]),
            _sflux((1.0, 1.0), (4.0, 1.0), (9.0, 1.0)),
        ),
    ],
)
def test_malformed_grids_fail_loud(call):
    with pytest.raises(ValueError):
        call()


def test_duplicate_wavelengths_are_accepted():
    bins = np.array([2.0, 3.0, 4.0, 6.0, 8.0])
    raw = _sflux((1.0, 1.0), (4.0, 1.0), (4.0, 1.0), (9.0, 1.0))
    out = read_sflux_binned(_CFG, bins, raw)
    assert np.all(np.isfinite(out["sflux_top"]))


def test_energy_log_counts_only_the_overlap_with_the_file(caplog):
    """Bins wider than the file are zero-filled, so the diagnostic must still read 100 %, not 67 %."""
    bins = np.arange(2.0, 9.0)
    raw = _sflux((3.0, 1.0), (7.0, 1.0))
    with caplog.at_level("INFO", logger="vulcan3._stellar_flux"), pytest.warns(RuntimeWarning, match="zero-filled"):
        read_sflux_binned(SimpleNamespace(**{**vars(_CFG), "dbin2": 1.0}), bins, raw)
    assert "conserving 100.00 % energy" in caplog.text
