"""Per-species composition / mass tables, loaded once from the config `com_file`."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from . import chem_funs, network as _network
from ._paths import resolve_data_path
from .config import default_config

__all__ = [
    "COM_FILE_PATH",
    "atom_list",
    "compo",
    "compo_array",
    "compo_row",
    "refuse_unbalanced_rows",
    "reservoir_errors",
    "species",
    "species_mass",
]

_CFG = default_config()
species = chem_funs.spec_list

# Resolved path of the composition table actually loaded at import. The table
# is import-frozen (ini_abun imports these arrays directly), so a later
# make_config(com_file=...) cannot change it; state._assert_frozen_knobs_match_import
# fails fast on a mismatch instead of silently using this default.
COM_FILE_PATH = resolve_data_path(_CFG.com_file)

with Path(COM_FILE_PATH).open() as _f:
    _columns = _f.readline()
    _num_ele = len(_columns.split()) - 2
_type_list = ["int"] * _num_ele
_type_list.insert(0, "U20")
_type_list.append("float")
compo = np.genfromtxt(resolve_data_path(_CFG.com_file), names=True, dtype=_type_list)
compo_row = list(compo["species"])

atom_list: tuple[str, ...] = tuple(
    name
    for name in compo.dtype.names  # type: ignore[union-attr]  # a structured array has names
    if name not in ("species", "mass")
)

# Upstream lists six species twice; two pairs disagree in mass. Both codes
# take the first row (`list.index`), kept for parity. Any other disagreeing
# duplicate raises, and so does an atom or charge count that disagrees in these two.
_PARITY_DUPLICATES = {"C2H4O", "CH3NO2"}


def _disagree(a: np.void, b: np.void, sp: str) -> bool:
    if sp in _PARITY_DUPLICATES:
        return tuple(a[name] for name in atom_list) != tuple(b[name] for name in atom_list)
    return bool(a.tolist() != b.tolist())


_seen: dict[str, int] = {}
_bad = [
    f"{sp} (lines {_seen[sp] + 2} and {i + 2})"
    for i, sp in enumerate(compo_row)
    if _seen.setdefault(sp, i) != i and _disagree(compo[_seen[sp]], compo[i], sp)
]
if _bad:
    raise ValueError(
        f"{COM_FILE_PATH}: duplicated species with disagreeing rows: "
        f"{', '.join(_bad)}. First row wins, so the physics would depend on "
        "file order. Fix the table; _PARITY_DUPLICATES excuses only a mass that "
        "differs in a known upstream duplicate, kept for parity."
    )

_ni = chem_funs.ni
_compo_array_np = np.zeros((_ni, len(atom_list)), dtype=np.float64)
for _i, _sp in enumerate(species):
    if _sp not in compo_row:
        raise ValueError(
            f"species {_sp!r} is used by the loaded network but has no row in "
            f"{COM_FILE_PATH}, so its atom counts and mass are unknown and "
            "elemental bookkeeping, mean molecular weight, and molecular "
            "diffusion would all be wrong."
        )
    _row = compo[compo_row.index(_sp)]
    for _j, _atom in enumerate(atom_list):
        _compo_array_np[_i, _j] = float(_row[_atom])
compo_array = jnp.asarray(_compo_array_np)


def refuse_unbalanced_rows(net: "_network.Network", counts: np.ndarray, names: tuple[str, ...]) -> None:
    """Refuse a network whose rows do not conserve every element and the charge.

    VULCAN 2 refuses such a network when it writes its chemistry code (make_chem_funs.py:727-747). Without the check an
    unbalanced row would load, and the atom-conservation projection would hide it by moving the atoms onto the
    reservoir species. A sink belongs in a product species with its true composition row. M carries nothing.

    Parameters
    ----------
    net : network.Network
        The parsed network.
    counts : np.ndarray [ni, n_columns]
        Each species' count of every composition column (elements and charge).
    names : tuple of str
        The column names of ``counts``.

    Raises
    ------
    ValueError
        Naming every forward row whose reactants and products differ in a column, and by how much.
    """
    padded = np.vstack([counts, np.zeros((1, counts.shape[1]))])  # the pad slot `ni` carries nothing
    made = np.einsum("rt,rtc->rc", net.product_stoich, padded[net.product_idx])
    used = np.einsum("rt,rtc->rc", net.reactant_stoich, padded[net.reactant_idx])
    change = made - used
    bad = [
        f"row {i} {net.Rf.get(i, '?')}: "
        + ", ".join(f"{names[c]} {change[i, c]:+g}" for c in np.flatnonzero(change[i]))
        for i in range(1, net.nr + 1, 2)
        if np.any(change[i] != 0.0)
    ]
    if bad:
        raise ValueError(
            f"{net.network_path}: {len(bad)} reaction(s) do not conserve every element and the charge: "
            + "; ".join(bad)
            + ". Give the sink product a composition row with its true atoms, or correct the equation."
        )


refuse_unbalanced_rows(chem_funs.NETWORK, _compo_array_np, atom_list)
# Molar mass (g/mol) per network species, first table row (`list.index`).
species_mass = np.array([float(compo["mass"][compo_row.index(sp)]) for sp in species], dtype=np.float64)


def reservoir_errors(reservoirs: object, atoms: list[str]) -> list[str]:
    """Errors for an `atom_reservoirs` mapping that cannot carry the atom-conservation correction.

    Each element of `atoms` needs a reservoir species of the loaded network that contains it, and the reservoirs'
    element-count matrix must be invertible (one species named for two elements is not). Entries for other elements
    are unused.

    Parameters
    ----------
    reservoirs : object
        The `atom_reservoirs` setting, expected as a mapping of element symbol to species name.
    atoms : list of str
        The run's `atom_list`.

    Returns
    -------
    list of str
        One message per problem, empty when the mapping is usable.
    """
    if not isinstance(reservoirs, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in reservoirs.items()
    ):
        return [f"atom_reservoirs={reservoirs!r} must map element symbols to species names, as {{H: H2, O: H2O}}."]
    errors = []
    for atom in atoms:
        sp = reservoirs.get(atom)
        if sp is None:
            errors.append(
                f"atom_reservoirs names no reservoir for {atom} (in atom_list): add {atom}: <its main carrier>."
            )
        elif sp not in species:
            errors.append(f"atom_reservoirs {atom}: {sp!r} is not a species of the loaded network.")
        elif atom not in atom_list or _compo_array_np[species.index(sp), atom_list.index(atom)] == 0.0:
            errors.append(f"atom_reservoirs {atom}: {sp} carries no {atom}.")
    if errors:
        return errors
    counts = np.array(
        [[_compo_array_np[species.index(reservoirs[r]), atom_list.index(a)] for a in atoms] for r in atoms]
    )
    if round(float(np.linalg.det(counts))) == 0:
        errors.append(
            f"atom_reservoirs { {a: reservoirs[a] for a in atoms} }: the reservoirs' element counts are singular, "
            "so the correction has no unique solution; give each element its own main carrier."
        )
    return errors
