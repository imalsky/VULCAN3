"""The `use_atom_conservation` switch and the `atom_reservoirs` mapping.

Covers the refusals, the import freeze, and both settings reaching the projection tables.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ATOMS = ["H", "O", "C", "N"]
DEFAULT = {"H": "H2", "O": "H2O", "C": "CO", "N": "N2", "S": "H2S"}


@pytest.mark.parametrize(
    ("reservoirs", "expect"),
    [
        (DEFAULT, None),  # S is outside the NCHO atom_list: its entry is unused
        ({"H": "H2", "O": "H2O", "C": "CO"}, "no reservoir for N"),
        ({**DEFAULT, "N": "XX"}, "'XX' is not a species"),
        ({**DEFAULT, "C": "H2"}, "H2 carries no C"),
        ({**DEFAULT, "C": "HCN", "N": "HCN"}, "singular"),
        (["H2", "H2O"], "must map element symbols"),
    ],
    ids=repr,
)
def test_a_reservoir_mapping_that_cannot_carry_the_correction_is_refused(reservoirs, expect):
    from vulcan3.composition import reservoir_errors

    errors = reservoir_errors(reservoirs, ATOMS)
    assert errors == [] if expect is None else any(expect in e for e in errors), errors


def test_a_config_that_changes_the_frozen_conservation_settings_is_flagged():
    """Both settings are import-frozen: a run that asks for others is refused, and the CLI relaunches for them."""
    from vulcan3 import cli
    from vulcan3.config import load_config

    assert cli._frozen_knob_mismatch(load_config("default")) == {}
    # An entry outside atom_list builds no table, so it does not count as a change.
    assert cli._frozen_knob_mismatch(load_config("default", atom_reservoirs={**DEFAULT, "S": "SO2"})) == {}
    assert cli._frozen_knob_mismatch(load_config("default", use_atom_conservation=False)) == {
        "VULCAN3_ATOM_CONSERVATION": "0"
    }
    assert cli._frozen_knob_mismatch(load_config("default", atom_reservoirs={**DEFAULT, "C": "CH4"})) == {
        "VULCAN3_ATOM_RESERVOIRS": "H:H2,O:H2O,C:CH4,N:N2,S:H2S"
    }


_CHILD = r"""
import sys
import vulcan3.jax_step as js
from vulcan3.chem_funs import spec_list
print("ENABLED", js._CHEM_PROJECTION_ENABLED)
print("RESERVOIRS", ",".join(spec_list[int(i)] for i in js._CHEM_RESERVOIR_IDX))
"""


@pytest.mark.parametrize(
    ("env", "enabled", "reservoirs"),
    [
        ({"VULCAN3_ATOM_RESERVOIRS": "H:H2,O:H2O,C:CH4,N:N2"}, True, "H2,H2O,CH4,N2"),
        ({"VULCAN3_ATOM_CONSERVATION": "0"}, False, ""),
    ],
)
def test_the_frozen_settings_build_the_projection_tables(env, enabled, reservoirs):
    root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-c", _CHILD],
        env={**os.environ, "JAX_PLATFORMS": "cpu", **env},
        capture_output=True,
        text=True,
        cwd=root,
        timeout=600,
        check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    assert f"ENABLED {enabled}" in res.stdout, res.stdout
    assert f"RESERVOIRS {reservoirs}\n" in res.stdout, res.stdout
