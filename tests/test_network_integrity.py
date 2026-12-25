"""Network-file integrity: no silent duplicates, positional photo indices, pinned T-range exposure."""

# The parser is positional and appends every reaction row, so a reaction
# repeated (in any section before photo, or reversed) is double-counted with no
# error. The vendored TiSNCHO network ships three such duplicates (an upstream
# data bug; no shipped config selects it): `parse_network` must REFUSE them
# (warn under `duplicates_ok=True`), and the networks the shipped configs DO
# select must stay clean.
#
# Photolysis rates are indexed by parser position, never by the id column.
# VULCAN's `make_chem_funs.py` renumbers a network file in place the first time
# it runs, but a fetched, hand-edited or never-run file keeps stale ids, and
# keying photolysis by them puts a rate in the wrong k_arr slot or out of range.
#
# The trailing `Temp` annotation column documents each thermal rate's fitted
# range. Nothing enforces it at runtime (matching VULCAN-master);
# jwst-transit-authority reports the exposure through
# `runtime_validation.rate_temp_range_exposure`. The pinned counts are for the
# shipped atm-file profiles and move only with the network files or the parser.

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _parse_quietly(net_rel_path: str):
    from vulcan3 import network as netmod

    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        net = netmod.parse_network(net_rel_path, duplicates_ok=True)
    dup_msgs = [str(w.message) for w in log if "duplicated reaction" in str(w.message)]
    return net, dup_msgs


def _configured_networks() -> list[str]:
    from vulcan3.config import load_config

    return sorted({load_config(p).network for p in glob.glob("src/vulcan3/configs/*.yaml")})


@pytest.mark.parametrize("net_rel", _configured_networks(), ids=os.path.basename)
def test_configured_networks_have_no_duplicate_reactions(net_rel):
    """No network a shipped config selects may contain a double-counted row or a stale photo/ion id column.

    Stale ids do not change the parse, but a cfg.remove_list entry read off the file would select the wrong
    reaction.
    """
    net, dup_msgs = _parse_quietly(net_rel)
    assert not dup_msgs, dup_msgs
    assert not net.stale_ids, net.stale_ids


@pytest.mark.parametrize("net_rel", _configured_networks(), ids=os.path.basename)
def test_configured_networks_write_m_on_both_sides_or_neither(net_rel):
    """A row with M on one side only gives its reverse no M factor (notes "Parity ledger"), so no shipped one loads."""
    net, _ = _parse_quietly(net_rel)
    one_sided = [net.Rf[i] for i in np.flatnonzero(net.is_forward) if net.is_three_body[i] != net.is_three_body[i + 1]]
    assert not one_sided, f"{net_rel}: M on one side only in {one_sided}; write M on both sides"


_SHIPPED_NETWORKS = sorted(glob.glob("src/vulcan3/thermo/*network*.txt"))
# Every vendored network except the C3 one, whose C3, C3H and C4 have no composition row (it cannot load; counted by
# hand its rows balance).
_SHIPPED_BALANCE_NETWORKS = [
    p for p in sorted(glob.glob(str(ROOT / "src/vulcan3/thermo/*network*.txt"))) if not p.endswith("_C3.txt")
]


@pytest.mark.parametrize("net_path", _SHIPPED_NETWORKS, ids=os.path.basename)
def test_no_reaction_row_is_dropped(net_path):
    """Every non-comment bracketed row must reach the parsed network.

    The id column is optional upstream (make_chem_funs.py:65-73 renumbers),
    so a row without one must still parse. Each row occupies a forward and a
    reverse slot.
    """
    with open(net_path) as fh:
        rows = sum(1 for ln in fh if ln.strip() and not ln.lstrip().startswith("#") and "[" in ln)
    net, _ = _parse_quietly(net_path)
    assert net.nr == 2 * rows, f"{net.nr // 2} rows parsed, {rows} in the file"


# The id column is optional (upstream never reads it); a blank id is a
# real reaction row and occupies a position like any other.
_SECTION_RE = re.compile(r"^(\d*)\s*\[")


def _file_ids_by_position(path: str) -> list[tuple[int, int, str]]:
    """Return (position, written_id, section) for every reaction row in `path`.

    Mirrors the section tracking in `network.parse_network` independently:
    forward reactions occupy the odd positions 1, 3, 5, ... and each row
    consumes two slots (forward + reverse).
    """
    out: list[tuple[int, int, str]] = []
    section = "thermal"
    pos = 1
    with open(path, errors="replace") as handle:
        for line in handle:
            s = line.strip()
            if s.startswith("#"):
                low = s.lower()
                if "photo disscoiation" in low or "photo dissociation" in low:
                    section = "photo"
                elif "ionization" in low or "ionisation" in low:
                    section = "ion"
                continue
            m = _SECTION_RE.match(s)
            if not m:
                continue
            out.append((pos, int(m.group(1) or 0), section))
            pos += 2
    return out


@pytest.mark.parametrize("net_path", _SHIPPED_NETWORKS, ids=os.path.basename)
def test_photo_rate_index_is_positional_and_in_range(net_path):
    """The photo/ion indices must be exactly the parser positions of the photo/ion rows, each an in-range forward slot.

    `k_arr` has `nr + 1` rows with row 0 unused, so a valid forward slot is
    odd and `<= nr`.
    """
    # duplicates_ok: the positional-index invariant holds regardless of
    # duplicated rows (TiSNCHO carries three;
    # test_duplicate_reactions_refuse_naming_the_equations pins the refusal).
    net, _ = _parse_quietly(net_path)
    indices = list(net.pho_rate_index.values()) + list(net.ion_rate_index.values())

    for idx in indices:
        assert 1 <= idx <= net.nr, (
            f"{os.path.basename(net_path)}: photo/ion index {idx} outside "
            f"[1, nr={net.nr}] -- this is the IndexError into k_arr"
        )
        assert idx % 2 == 1, (
            f"{os.path.basename(net_path)}: photo/ion index {idx} is even, so it "
            "names a REVERSE slot; photolysis has no reverse"
        )

    positions = sorted(pos for pos, _fid, sec in _file_ids_by_position(net_path) if sec in ("photo", "ion"))
    assert sorted(indices) == positions, (
        f"{os.path.basename(net_path)}: photo/ion indices are not parser positions. "
        "They must come from the position, not the file's id column."
    )


def test_stale_id_warning_fires_only_on_stale_rows():
    """A stale file must announce itself; a renumbered one must stay quiet."""
    from vulcan3.legacy_io import _warn_stale_reaction_ids

    with pytest.warns(RuntimeWarning, match="remove_list"):
        _warn_stale_reaction_ids("net.txt", [(781, 783, "H2O -> H + OH")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_stale_reaction_ids("net.txt", [])


def test_a_radiative_section_is_refused(tmp_path):
    """Every rate path zeroes a radiative slot, so the section must refuse."""
    from vulcan3 import network as netmod

    f = tmp_path / "net.txt"
    f.write_text("# two-body\n1  [ H + H -> H2 ]  1.0E-10  0.0  0.0\n# radiative\n")
    with pytest.raises(ValueError, match="radiative-recombination"):
        netmod.parse_network(f)


@pytest.mark.parametrize(
    "rows",
    [
        "1  [ H + H -> H2 ]  1.0E-10  0.0",
        "1  [ H + H -> H2 ]  1.0E-10  x  0.0",
        "# 3-body\n1  [ H + H + M -> H2 + M ]  1.0E-30  0.0  0.0  1.0E-10",
    ],
    ids=["two-body short", "two-body non-numeric", "k_inf short"],
)
def test_a_rate_row_with_missing_coefficients_is_refused(tmp_path, rows):
    """VULCAN 2 raises on `float(columns[k])` (`op.py:151-159`); a short row must not become rate 0."""
    from vulcan3 import network as netmod

    f = tmp_path / "net.txt"
    f.write_text(f"{rows}\n# reverse stops\n")
    with pytest.raises(ValueError, match=r"net\.txt:\d+: .*H \+ H.*numeric rate coefficient"):
        netmod.parse_network(f)


def test_an_unknown_special_reaction_is_refused(tmp_path):
    """Only OH + CH3 + M has a hardcoded form; VULCAN 2 leaves any other special row without a rate and fails."""
    from vulcan3 import network as netmod

    f = tmp_path / "net.txt"
    f.write_text(
        "1  [ H + H -> H2 ]  1.0E-10  0.0  0.0\n# special\n3  [ OH + CH4 + M -> CH3OH + H + M ]\n# reverse stops\n"
    )
    with pytest.raises(ValueError, match=r"OH \+ CH4 \+ M -> CH3OH \+ H \+ M.*OH \+ CH3 \+ M -> CH3OH \+ M"):
        netmod.parse_network(f)


def test_a_network_without_the_reverse_stops_line_is_refused(tmp_path):
    """VULCAN 2 reads `stop_rev_indx` unset and fails (`op.py:289`); no default is guessed."""
    from vulcan3 import network as netmod

    f = tmp_path / "net.txt"
    f.write_text("1  [ H + H -> H2 ]  1.0E-10  0.0  0.0\n")
    with pytest.raises(ValueError, match="# reverse stops"):
        netmod.parse_network(f)


@pytest.mark.parametrize(
    "rows",
    [
        "1  [ H + OH -> H2O ]  1.0E-10  0.0  0.0\n3  [ H2O -> OH + H ]  1.0E-10  0.0  0.0",
        (
            "1  [ H + H + M -> H2 + M ]  1.0E-30  0.0  0.0\n"
            "# 3-body reactions without high-pressure rates\n3  [ H + H + M -> H2 + M ]  1.0E-30  0.0  0.0"
        ),
        "1  [ H + H + 2*M -> H2 + M ]  1.0E-30  0.0  0.0",
    ],
    ids=["reversed", "across sections", "2*M"],
)
def test_a_reversed_or_cross_section_duplicate_and_a_multiple_M_are_refused(tmp_path, rows):
    """A thermal row repeated in reverse or in another section is double-counted; `2*M` would count as one M."""
    from vulcan3 import network as netmod

    f = tmp_path / "net.txt"
    f.write_text(f"{rows}\n# reverse stops\n")
    with pytest.raises(ValueError, match=r"duplicated reaction|more than one M"):
        netmod.parse_network(f)


def test_a_photolysis_branch_gap_is_refused(tmp_path):
    """Branches 1..n run in J order; VULCAN 2 raises on the missing `pho_rate_index[(sp, 2)]` (`op.py:2785`)."""
    from vulcan3 import network as netmod

    f = tmp_path / "net.txt"
    f.write_text(
        "1  [ H + OH -> H2O ]  1.0E-10  0.0  0.0\n# reverse stops\n# photo\n"
        "3  [ H2O -> H + OH ]  H2O  1\n5  [ H2O -> H + H + O ]  H2O  3\n"
    )
    with pytest.raises(ValueError, match=r"H2O.*branch.*\[2\]"):
        netmod.parse_network(f)


def test_a_repeated_photolysis_branch_number_is_refused(tmp_path):
    """VULCAN 2 keeps only the later row's J (`op.py:245`), leaving the earlier one at rate 0; both must be named."""
    from vulcan3 import network as netmod

    f = tmp_path / "net.txt"
    f.write_text(
        "1  [ H + OH -> H2O ]  1.0E-10  0.0  0.0\n# reverse stops\n# photo\n"
        "3  [ H2O -> H + OH ]  H2O  1\n5  [ H2O -> H + H + O ]  H2O  1\n"
    )
    with pytest.raises(ValueError, match=r"H2O -> H \+ H \+ O.*H2O branch 1.*H2O -> H \+ OH"):
        netmod.parse_network(f)


def test_duplicate_reactions_refuse_naming_the_equations():
    """TiSNCHO's three upstream duplicates must refuse by default, warn on opt-in."""
    from vulcan3 import network as netmod

    with pytest.raises(ValueError, match="3 duplicated reaction"):
        netmod.parse_network("thermo/TiSNCHO_photo_network.txt")

    _net, dup_msgs = _parse_quietly("thermo/TiSNCHO_photo_network.txt")
    assert len(dup_msgs) == 1
    msg = dup_msgs[0]
    for eq in ("TiO2 + M -> Ti + O2 + M", "TiO + M -> Ti + O + M", "VO + M -> V + O + M"):
        assert eq in msg


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        ("1992OLD/LOG8426-8430 250-2580", ((250.0, 2580.0),)),
        ("Estimate 300-2.50E4", ((300.0, 25000.0),)),  # sci-notation upper bound
        ("2007GAN/GLO6679-6692 298", ((298.0, 298.0),)),  # bare measurement T
        ("1981PET/SAP771 1560-2270, 1500-1900", ((1560.0, 2270.0), (1500.0, 1900.0))),
        ("1986TSA/HAM1087300-2500", ()),  # reference fused to range: refuse
        ("1991DEA/DAV183-1911500-4200", ()),  # fused, inverted: refuse
        ("--", ()),
        ("KIDA", ()),
    ],
)
def test_temp_range_annotation_parser(annotation, expected):
    """Strict end-of-row scan: real ranges parse, garbled ones refuse."""
    from vulcan3.network import _parse_temp_ranges

    assert _parse_temp_ranges(annotation.split()) == expected


# any/all = rows outside the union of their documented ranges in >=1 / all
# profile layers; no_range = rows whose annotation has no parseable range.
_EXPOSURE = {
    "HD189": {"thermal_rows": 389, "no_range": 95, "any_outside": 290, "all_outside": 43},
    "HD209": {"thermal_rows": 389, "no_range": 95, "any_outside": 290, "all_outside": 58},
    "W39b": {"thermal_rows": 531, "no_range": 150, "any_outside": 199, "all_outside": 70},
}


@pytest.mark.parametrize("cfg_name", sorted(_EXPOSURE), ids=str)
def test_shipped_profile_temp_range_exposure_is_pinned(cfg_name):
    """The out-of-range exposure of each shipped case is known and stays known."""
    from vulcan3 import runtime_validation as rv
    from vulcan3.config import load_config

    cfg = load_config(cfg_name)
    net, _ = _parse_quietly(cfg.network)
    prof = np.genfromtxt(f"src/vulcan3/{cfg.atm_file}", names=True, skip_header=1)
    temp_col = next(n for n in prof.dtype.names if n.lower().startswith("temp"))
    exposure = rv.rate_temp_range_exposure(net, np.asarray(prof[temp_col], float))
    assert exposure == _EXPOSURE[cfg_name]


# A network whose species lack a composition row cannot be integrated: atom
# counts and mass drive elemental bookkeeping, mean molecular weight, and
# molecular diffusion. The shipped C3 network uses C3, which upstream's
# all_compose.txt never defines. The composition table is import-frozen, so
# selecting that network needs a fresh process.
def test_network_species_without_composition_row_refuse():
    child = (
        "import os, sys, warnings; warnings.filterwarnings('ignore');"
        "os.environ['JAX_PLATFORMS']='cpu';"
        "os.environ['VULCAN3_NETWORK']='thermo/SNCHO_photo_network_C3.txt';"
        "os.environ['VULCAN3_ATOM_LIST']='H,O,C,N,S';"
        f"sys.path.insert(0, {str(ROOT / 'src')!r});"
        "from vulcan3 import composition"
    )
    proc = subprocess.run(
        [sys.executable, "-c", child],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode != 0, "C3 network loaded despite having no C3 composition row"
    assert "C3" in proc.stderr, proc.stderr


def test_the_shared_network_tables_are_read_only():
    """`setup_var_k` hands every caller the one parse in `chem_funs.NETWORK`: a write reaches the next rate build."""
    import dataclasses

    from vulcan3.chem_funs import NETWORK

    arrays = [getattr(NETWORK, f.name) for f in dataclasses.fields(NETWORK)]
    arrays = [a for a in arrays if isinstance(a, np.ndarray)]
    assert len(arrays) >= 16
    for a in arrays:
        with pytest.raises(ValueError, match="read-only"):
            a.flat[0] = a.flat[0]


def _counts(net):
    from vulcan3 import composition

    names = composition.atom_list
    rows = {str(r["species"]): r for r in composition.compo[::-1]}  # first table row wins, as the code takes it
    return np.asarray([[float(rows[sp][a]) for a in names] for sp in net.species]), names


@pytest.mark.parametrize("path", _SHIPPED_BALANCE_NETWORKS, ids=os.path.basename)
def test_every_row_of_a_shipped_network_conserves_every_element_and_the_charge(path):
    """VULCAN 2's load-time check (make_chem_funs.py:727-747): an unbalanced row would hide behind the projection."""
    from vulcan3 import composition
    from vulcan3.network import parse_network

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # TiSNCHO's known duplicate rows
        net = parse_network(path, duplicates_ok=True)
    counts, names = _counts(net)
    composition.refuse_unbalanced_rows(net, counts, names)


def test_a_row_that_loses_atoms_is_refused_with_its_equation():
    """A one-way sink to nothing, as a haze row with no composition would be, must not load."""
    from dataclasses import replace

    from vulcan3 import chem_funs, composition

    net = chem_funs.NETWORK
    counts, names = _counts(net)
    i = 1  # the first forward row: drop its first product
    stoich = net.product_stoich.copy()
    stoich[i, 0] = 0.0
    with pytest.raises(ValueError, match=rf"row {i} .*do not conserve|do not conserve.*row {i} "):
        composition.refuse_unbalanced_rows(replace(net, product_stoich=stoich), counts, names)


@pytest.mark.parametrize("path", _SHIPPED_BALANCE_NETWORKS, ids=os.path.basename)
def test_every_species_of_a_shipped_network_has_its_data_files(path):
    """A network whose NASA-9 or cross-section files were left out loads as a file and stops at setup."""
    net, _ = _parse_quietly(path)
    thermo = Path(path).parent
    no_nasa9 = [sp for sp in net.species if not (thermo / "NASA9" / f"{sp}.txt").is_file()]
    photo_species = sorted({sp for sp, _ in net.pho_rate_index})
    no_cross = [sp for sp in photo_species if not (thermo / "photo_cross" / sp / f"{sp}_cross.csv").is_file()]
    assert not no_nasa9, f"no NASA-9 file for {no_nasa9}"
    assert not no_cross, f"no cross-section file for {no_cross}"
