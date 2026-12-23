"""Pre-run configuration validation for the standalone VULCAN3 runtime."""

from __future__ import annotations

import importlib.util
import math
import numbers
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import chem_funs
from ._paths import resolve_data_path
from ._validate_numbers import _as_float, _validate_numerical_bounds
from .config import _ELEMENT_RATIO_KEY

if TYPE_CHECKING:
    from collections.abc import Sequence

    import jax.numpy as jnp

    from .config import Config
    from .network import Network

__all__ = [
    "MissingAtomError",
    "RuntimeConfigError",
    "rate_temp_range_exposure",
    "refuse_missing_atoms",
    "validate_runtime_config",
]


# Knobs read as lists or mappings throughout setup and the runner: `null` in a config is not "empty".
_LIST_KNOBS = (
    "condense_sp",
    "non_gas_sp",
    "fix_species",
    "T_cross_sp",
    "scat_sp",
    "use_fix_sp_bot",
    "remove_list",
    "const_mix",
    "atom_list",
    "loss_ex",
)
# Knobs read as `{species: value}`: a list would reach `dict(...)` or a string index in setup.
_MAPPING_KNOBS = ("use_fix_sp_bot", "const_mix")
# Knobs whose entries (or mapping keys) are species names; `_validate_list_shapes` refuses anything else.
_NAME_KNOBS = (
    "condense_sp",
    "non_gas_sp",
    "fix_species",
    "T_cross_sp",
    "scat_sp",
    "use_fix_sp_bot",
    "const_mix",
    "atom_list",
    "loss_ex",
    "conver_ignore",
    "diff_esc",
    "plot_spec",
    "use_relax",
)


_HEADER = "Unsupported or invalid VULCAN3 runtime configuration:\n- "


class RuntimeConfigError(ValueError, RuntimeError):
    """A config the runtime refuses."""


class MissingAtomError(RuntimeConfigError):
    """A column holds none of a conserved atom, so its relative loss is 0/0 and no trial could ever be accepted."""


def refuse_missing_atoms(atom_ini: np.ndarray, atom_order: Sequence[str]) -> None:
    """Raise `MissingAtomError` for any conserved atom whose column total is zero.

    Parameters
    ----------
    atom_ini : array of float [n_atoms] or [lanes, n_atoms]
        Column totals, in `atom_order`: `cfg.atom_list` minus `cfg.loss_ex`.
    atom_order : sequence of str [n_atoms]
        The atoms' names.

    Raises
    ------
    MissingAtomError
        Naming the atoms, and the lanes when `atom_ini` has a lane axis.
    """
    totals = np.asarray(atom_ini)
    lanes, columns = np.nonzero(np.atleast_2d(totals) == 0.0)
    if columns.size:
        atoms = sorted({atom_order[c] for c in columns})
        where = f" in lane {sorted(set(lanes.tolist()))[:8]}" if totals.ndim > 1 else ""
        raise MissingAtomError(
            f"the column holds no {', '.join(atoms)}{where}: a conserved atom's relative loss is then 0/0, so no trial "
            f"could be accepted. Add it to `loss_ex`, or give the column some."
        )


def _validate_list_shapes(cfg: Config) -> list[str]:
    """Errors for a list knob that is null, a bare string, or holds entries that are not names (or, for ids, integers).

    A bare string is read letter by letter (`CO` as C and O), and YAML 1.1 reads an unquoted `NO`, `ON` or `OFF` as a
    boolean, so the later membership checks would name `False` and not the cause.
    """
    errors: list[str] = []
    for key in dict.fromkeys((*_LIST_KNOBS, *_NAME_KNOBS)):
        value = getattr(cfg, key)
        if value is None:
            if key in _LIST_KNOBS:
                errors.append(f"{key} is None: set an empty list or mapping.")
        elif isinstance(value, str):
            errors.append(f"{key}={value!r} is a bare string, read letter by letter: write a list, [{value}].")
        elif key in _MAPPING_KNOBS and not isinstance(value, Mapping):
            errors.append(
                f"{key}={value!r} must be a mapping of species to value, such as {{H2: 0.9}}; write {{}} for none."
            )
        elif key == "remove_list":
            bad = [
                i for i in value if isinstance(i, bool) or not (isinstance(i, numbers.Real) and float(i).is_integer())
            ]
            if bad:
                errors.append(f"remove_list entries {bad} must be integer reaction ids, written without quotes.")
        else:
            bad = [sp for sp in value if not isinstance(sp, str)]
            if bad:
                errors.append(
                    f"{key} entries {bad} are not species names: YAML reads an unquoted NO, ON, OFF or YES as a "
                    "boolean. Quote the name, as 'NO'."
                )
    return errors


def _validate_abundance_preset(cfg: Config) -> list[str]:
    """Check that the EQ seed's abundance preset parses and covers the network.

    The file is read as `SYMBOL log10(n_X/n_H)+12` rows. The seed needs a
    finite, positive ratio for hydrogen and for every element the loaded
    network contains; a truncated or hand-mangled file otherwise drops an
    element silently (its species then cannot form at all).
    """
    if cfg.ini_mix != "EQ":
        return []
    from . import ini_abun

    rel = cfg.fastchem_solar_abundance_file
    if not rel or not resolve_data_path(rel).exists():
        return []  # unset or missing is reported by the caller
    try:
        ratios = ini_abun.read_abundances(resolve_data_path(rel))
    except (OSError, ValueError) as exc:
        return [f"abundance preset {rel!r} does not parse: {exc}"]
    bad = [
        sp
        for sp in ini_abun.seed_elements(cfg)
        if not math.isfinite(ratios.get(sp, math.nan)) or ratios.get(sp, 0.0) <= 0.0
    ]
    if bad:
        message = (
            f"abundance preset {rel!r} has no finite, positive abundance for "
            f"{', '.join(bad)}, which the {cfg.network!r} "
            "network contains. Every element of the loaded network must have "
            "a row in the preset."
        )
        return [message]
    return []


def _validate_network_assets(cfg: Config) -> list[str]:
    """Return a list of human-readable errors for missing network-linked assets.

    Checks what produces cryptic downstream errors if wrong (a network species
    missing from the composition table already fails `import
    vulcan3.composition`):
    1. Every photodissociation species has a cross-section file
       (`<cross_folder><sp>/<sp>_cross.csv`).
    2. cfg.atom_list entries are recognised column headers in all_compose.txt.
    3. Every atom_list element outside loss_ex is carried by some network
       species: otherwise its initial column is 0 and the per-step atom_loss
       is 0/0 = NaN, which rejects every step down to dt_min and the run never
       converges (loss_ex elements are left out of that check).
    """
    errors: list[str] = []

    com_path = resolve_data_path(cfg.com_file)
    if not com_path.exists():
        return errors  # file-existence error already captured by caller

    with Path(com_path).open() as f:
        header = f.readline().split()
        rows = {r[0]: r[1:] for r in (line.split() for line in f) if r}
    compose_atoms = set(header[1:])  # every column after 'species' (elements, 'e', 'mass')
    net_name = cfg.network

    # 1. Photo species need a cross-section file.
    if bool(cfg.use_photo):
        cross_folder = resolve_data_path(cfg.cross_folder)
        for sp in chem_funs.NETWORK.photo_sp:
            cross_csv = cross_folder / sp / f"{sp}_cross.csv"
            if not cross_csv.exists():
                errors.append(
                    f"Photo species {sp!r} has no cross-section file at "
                    f"{cfg.cross_folder}{sp}/{sp}_cross.csv. "
                    f"Add the file or remove {sp!r} from photo reactions."
                )

    # An `<X>_H` key for a symbol the table lacks is a typo (config.py
    # accepts any `<X>_H` so a new network's element can carry one).
    for key in vars(cfg):
        if _ELEMENT_RATIO_KEY.fullmatch(key) and key[:-2] not in compose_atoms:
            errors.append(f"{key!r}: {key[:-2]!r} is not an element of {cfg.com_file}.")

    # 2. Refuse atom_list entries not in the composition table header.
    for atom in cfg.atom_list:
        if atom not in compose_atoms:
            errors.append(
                f"atom_list entry {atom!r} is not a column in {cfg.com_file} "
                f"(available: {sorted(compose_atoms)}). "
                f"Update atom_list or add a column to the composition table."
            )
            continue
        # 3. ... and must occur in at least one network species.
        if atom in cfg.loss_ex:
            continue
        col = header.index(atom) - 1
        carried = any(float(rows[sp][col]) > 0 for sp in chem_funs.spec_list if sp in rows)
        # Without use_solar the seed reads `<X>_H` for every carried element
        # (ini_abun._base_vector).
        if carried and atom != "H" and cfg.use_solar is not True and not hasattr(cfg, f"{atom}_H"):
            errors.append(f"use_solar is off and {atom!r} has no `{atom}_H` (n_{atom}/n_H) in the config.")
        if not carried:
            errors.append(
                f"atom_list entry {atom!r} has no species in network {net_name!r}, "
                "so its initial column is zero and every step fails the "
                f"atom-conservation check. Remove {atom!r} from atom_list or "
                f"use a network with {atom!r} species."
            )

    return errors


def _validate_open_column(cfg: Config) -> list[str]:
    # A boundary flux, escape or a pin moves the element columns by design, and so does condensation: the hydrostatic
    # rebalance scales the gas only, and the condensate is clipped at zero (notes "Stage repair and element budget").
    # The budget compares what is left closed with each other, so it needs two columns.
    from .composition import atom_list, budget_columns

    open_by = [
        key
        for key in (
            "use_topflux",
            "use_botflux",
            "use_fix_sp_bot",
            "use_fix_H2He",
            "fix_species",
            "use_condense",
            "diff_esc",
        )
        if getattr(cfg, key)
    ]
    if not open_by or not math.isfinite(_as_float(cfg.element_budget_tol)):
        return []
    if not set(cfg.atom_list) <= set(atom_list):  # refused by the network check
        return []
    judged = [a for a in cfg.atom_list if a not in cfg.loss_ex]
    closed = [judged[i] for i in budget_columns(cfg)[1]]
    if len(closed) < 2:
        return [
            (
                f"{', '.join(open_by)} open the column, so element_budget_tol={cfg.element_budget_tol:g} has nothing "
                f"to compare (closed elements: {', '.join(closed) or 'none'}; it needs two): set "
                "element_budget_tol: .inf to stop on VULCAN 2's criteria."
            )
        ]
    return []


def _validate_diffusion_flags(cfg: Config) -> list[str]:
    """Return errors for a molecular-diffusion option that is switched on where the run would ignore it."""
    errors: list[str] = []
    if not bool(cfg.use_moldiff):
        errors.extend(
            f"{key}=True needs use_moldiff=True: with molecular diffusion off the option does nothing. Set "
            f"use_moldiff=True or {key}=False."
            for key in ("use_vm_mol", "use_settling")
            if bool(getattr(cfg, key))
        )
    if list(cfg.diff_esc) and not bool(cfg.use_moldiff):
        errors.append(
            f"diff_esc={list(cfg.diff_esc)} needs use_moldiff=True: the escape flux is -Dzz y (1/Hp - m g/(k T)) at "
            "the top, and Dzz is zero with molecular diffusion off. Set use_moldiff=True or diff_esc=[]."
        )
    if bool(cfg.use_hybrid_vm_mol) and not bool(cfg.use_vm_mol):
        errors.append(
            "use_hybrid_vm_mol=True needs use_vm_mol=True: the hybrid scheme switches the upwind velocity, which is "
            "off. Set use_vm_mol=True or use_hybrid_vm_mol=False."
        )
    return errors


def _validate_condensation(cfg: Config) -> list[str]:
    """Return errors for an unsupported or silently-inert condensation config.

    Forward-run validation only, applied to every consumer identically.

    The completed *pinned* condensation state is not differentiable-through
    (transient snapshot, discrete phase switches); the autodiff entry points in
    `steady_state_grad.py` enforce that, not this check (README.md, Limits).
    """
    if not bool(cfg.use_condense):
        return []

    from ._saturation import _SUPPORTED_CONDENSABLES
    from .conden import SUPPORTED_CONDEN_KINETICS

    errors: list[str] = []
    condense_sp = list(cfg.condense_sp)

    if not condense_sp:
        errors.append(
            "use_condense=True with an empty condense_sp: nothing would "
            "condense. List the condensable gas species, or set "
            "use_condense=False."
        )

    # The condensation growth coefficient Dg IS the molecular-diffusion Dzz,
    # which setup zeros when use_moldiff=False, so every condensation rate
    # would silently be zero. Refuse rather than run inert.
    if not bool(cfg.use_moldiff):
        errors.append(
            "use_condense=True requires use_moldiff=True: the condensation "
            "growth coefficient Dg is the molecular-diffusion coefficient Dzz, "
            "which is zeroed when use_moldiff=False, so every condensation rate "
            "would silently be zero."
        )

    # Master relaxes H2O and NH3 against the saturation curves it builds for condense_sp only (op.py:1335, :1374).
    from .conden import RELAX_SPECIES

    unsaturated = sorted(sp for sp in RELAX_SPECIES & set(cfg.use_relax) if sp not in condense_sp)
    if unsaturated:
        errors.append(
            f"use_relax entries {unsaturated} are not in condense_sp, so they have no saturation curve to relax to. "
            "Add them to condense_sp, or take them out of use_relax."
        )

    if not _as_float(cfg.start_conden_time) <= _as_float(cfg.stop_conden_time):
        errors.append(
            f"stop_conden_time={cfg.stop_conden_time!r} must be a number >= "
            f"start_conden_time={cfg.start_conden_time!r}: the condensation window would never open."
        )

    # Support tier: kinetics-ported condensates vs saturation-only (H2S).
    sat_only = sorted(set(_SUPPORTED_CONDENSABLES) - set(SUPPORTED_CONDEN_KINETICS))
    for sp in condense_sp:
        if sp not in _SUPPORTED_CONDENSABLES:
            errors.append(
                f"condense_sp entry {sp!r} is not a supported condensate. "
                f"Condensation kinetics are ported for "
                f"{sorted(SUPPORTED_CONDEN_KINETICS)}; {sat_only} have "
                "saturation data only (capping/cold-trap, no conden reactions, "
                "as in VULCAN-master). New condensates must be added "
                "explicitly with physical constants and tests."
            )
    return errors


def _validate_condensation_network(cfg: Config, net: Network) -> list[str]:
    """Return errors for condensation settings that the network `net` makes inert or contradictory.

    Master accepts each of them and runs on (build_atm.py:267, :603, :734; op.py:314-316 against :1141-1142).
    """
    if not bool(cfg.use_condense):
        return []
    from .conden import GAS_TO_CONDENSATE, RELAX_SPECIES, SUPPORTED_CONDEN_KINETICS

    errors: list[str] = []
    # A condensate outside non_gas_sp is diffused as a gas, left unsettled and counted in the mixing-ratio sum.
    as_gas = [
        cond
        for cond in (GAS_TO_CONDENSATE.get(sp) for sp in cfg.condense_sp)
        if cond in net.species_idx and cond not in cfg.non_gas_sp
    ]
    if as_gas:
        errors.append(
            f"condensates {as_gas} are not in non_gas_sp, so they would diffuse as gases and not settle. Add them to "
            "non_gas_sp."
        )

    # The condensation update rewrites the rate of every live row at each step, so removing one has no effect. A
    # relaxed gas has no live row: its rate is held at zero.
    # A row counts only as its gas's full condensation reaction, as `conden.make_conden_spec` matches it.
    live = np.flatnonzero(net.is_conden & net.is_forward)
    sides = {int(i): [s.strip() for s in net.Rf[int(i)].partition(" -> ")[::2]] for i in live}
    rows = {gas: i for i, (gas, product) in sides.items() if GAS_TO_CONDENSATE.get(gas) == product}
    relaxed = RELAX_SPECIES & set(cfg.use_relax)
    removed = {int(i) for i in cfg.remove_list}
    undone = {
        sp: row for sp, row in rows.items() if sp in cfg.condense_sp and sp not in relaxed and removed & {row, row + 1}
    }
    if undone:
        errors.append(
            f"remove_list names the condensation reactions {[net.Rf[row] for row in undone.values()]}, which the "
            f"condensation update switches back on at each step. Take {sorted(undone)} out of condense_sp."
        )

    # Relaxation writes to the condensate's column, so it needs that species (a bare KeyError otherwise).
    no_condensate = sorted(
        sp for sp in relaxed if sp in net.species_idx and GAS_TO_CONDENSATE[sp] not in net.species_idx
    )
    if no_condensate:
        errors.append(
            f"use_relax entries {no_condensate} need their condensates "
            f"{[GAS_TO_CONDENSATE[sp] for sp in no_condensate]} in the network {cfg.network!r}. Use a network that "
            "has them, or take the entries out of use_relax."
        )

    # A kinetics condensate with no network row can still act through relaxation, the initial cold trap, a fix_species
    # pin or the surface-saturation pin. With none of them it only leaves the step error estimate (op.py:2957-2958).
    cold_trap = bool(cfg.use_ini_cold_trap) and cfg.ini_mix != "table"
    inert = [
        sp
        for sp in cfg.condense_sp
        if sp in SUPPORTED_CONDEN_KINETICS
        and sp not in rows
        and not (sp in relaxed and GAS_TO_CONDENSATE[sp] in net.species_idx)
        and not cold_trap
        and sp not in cfg.fix_species
        and not (sp == "H2O" and bool(cfg.use_sat_surfaceH2O))
    ]
    if inert:
        errors.append(
            f"condense_sp entries {inert} would do nothing: the network {cfg.network!r} has no condensation reaction "
            "for them, and no use_relax, use_ini_cold_trap, fix_species or use_sat_surfaceH2O setting acts on them. "
            "They would only leave the step error estimate. Use a network with the reactions, or remove the entries."
        )
    return errors


def _validate_names(cfg: Config) -> list[str]:
    """Errors for a reaction id or an output name the run would read wrongly without a word."""
    errors: list[str] = []
    # Master's rate table is a dict (store.py:26), so an id outside the network is a silent no-op there (op.py:314-316).
    nr = chem_funs.NETWORK.nr
    bad_rows = [i for i in cfg.remove_list if not 1 <= int(i) <= nr]
    if bad_rows:
        errors.append(f"remove_list ids {bad_rows} are not reactions of {cfg.network!r}: give ids in [1, {nr}].")
    # The cfg snapshot and the end-of-run messages strip the 4-character suffix (legacy_io, as master does).
    # The output folder is made, not a folder inside the name, so a path would fail after the run.
    out_name = str(cfg.out_name)
    if not (out_name.endswith(".vul") and len(out_name) > len(".vul") and Path(out_name).name == out_name):
        errors.append(
            f"out_name={cfg.out_name!r} must be a file name, with no folder, ending in '.vul', e.g. 'run1.vul'. "
            "Set output_dir for the folder."
        )
    return errors


def _required_paths(cfg: Config) -> list[tuple[str, str]]:
    """Return `(key, path)` for every input file the config's switches make the run read."""
    required_paths = [("network", cfg.network), ("com_file", cfg.com_file)]
    # Only a file atmosphere reads atm_file (`_tp_kzz.load_TPK`; master build_atm.py:355-362).
    if cfg.atm_type == "file":
        required_paths.append(("atm_file", cfg.atm_file))
    if bool(cfg.use_photo):
        required_paths.extend(
            [
                ("cross_folder", cfg.cross_folder),
                ("sflux_file", cfg.sflux_file),
            ]
        )
    # A saved run or a table seeds the T-P profile (`_tp_kzz.load_TPK`) or the abundances (`ini_abun`).
    if {"vulcan_ini", "table"} & {cfg.atm_type, cfg.ini_mix}:
        required_paths.append(("vul_ini", cfg.vul_ini))
    if bool(cfg.use_topflux):
        required_paths.append(("top_BC_flux_file", cfg.top_BC_flux_file))
    if bool(cfg.use_botflux):
        required_paths.append(("bot_BC_flux_file", cfg.bot_BC_flux_file))
    if cfg.ini_mix == "EQ":
        required_paths.append(
            (
                "fastchem_solar_abundance_file",
                cfg.fastchem_solar_abundance_file,
            )
        )
    return required_paths


def validate_runtime_config(cfg: Config) -> None:  # noqa: C901 (one refusal per knob, in order)
    """Raise `RuntimeConfigError` if cfg is unsupported or required files are missing.

    Aggregates every configuration error (flag consistency, required
    files, network assets, abundance preset, numerical bounds) and raises once
    so the user sees all problems at once; returns None on success. Relative
    asset paths resolve as the run resolves them (`resolve_data_path`: the
    current directory first, then the package data).

    Parameters
    ----------
    cfg : Config
        The run's config.

    Raises
    ------
    RuntimeConfigError
        If a list knob is None, a bare string or holds a non-name, or any check fails; the message lists every
        failure.
    """
    shape_errors = _validate_list_shapes(cfg)
    if shape_errors:
        raise RuntimeConfigError(_HEADER + "\n- ".join(shape_errors))
    errors: list[str] = []
    species = set(chem_funs.spec_list)

    # Master indexes non_gas_sp into the species list under condensation and settling (op.py:1431, build_atm.py:613).
    if bool(cfg.use_condense) or bool(cfg.use_settling):
        errors.extend(
            f"non_gas_sp entry {sp!r} is not in the network {cfg.network!r}; remove it or use a network that has it."
            for sp in cfg.non_gas_sp
            if sp not in species
        )
    if bool(cfg.use_ion) and "e" not in species:
        errors.append(f"use_ion=True needs the species 'e', which {cfg.network!r} does not have.")
    if bool(cfg.use_ion) and not bool(cfg.use_photo):
        errors.append("use_ion=True requires use_photo=True in VULCAN3.")

    # Master indexes these lists into the species list and fails on a name it lacks (op.py:999, :1045-1046).
    for key in ("conver_ignore", "diff_esc"):
        unknown = [sp for sp in getattr(cfg, key) if sp not in species]
        if unknown:
            errors.append(
                f"{key} entries {unknown} are not in the network {cfg.network!r}; remove them or use a network that "
                "has them."
            )

    errors.extend(_validate_names(cfg))
    fix_sp = list(cfg.fix_species)
    if fix_sp and not bool(cfg.use_condense):
        errors.append("fix_species is set but use_condense=False; this configuration is inconsistent.")
    if fix_sp and bool(cfg.use_condense) and bool(cfg.fix_species_from_coldtrap_lev):
        # A cold-trap pin reads the entry's saturation curve, built for condense_sp only. Without one the pin fires and
        # holds no layer; master raises a KeyError there (op.py:881).
        from .conden import WHOLE_COLUMN_CONDENSATES

        no_curve = [sp for sp in fix_sp if sp not in cfg.condense_sp and sp not in WHOLE_COLUMN_CONDENSATES]
        if no_curve:
            errors.append(
                f"fix_species entries {no_curve} have no saturation curve, so with "
                "fix_species_from_coldtrap_lev=True they would pin no layer. Add them to condense_sp, or set "
                "fix_species_from_coldtrap_lev=False to pin their whole column."
            )
    if fix_sp:
        # Otherwise an entry absent from the import-locked network dies later
        # on a bare `.index()` ValueError naming neither species nor remedy.
        missing = [sp for sp in fix_sp if sp not in species]
        if missing:
            errors.append(
                f"fix_species entries not in the loaded network: {missing}. "
                f"The network is import-locked, so this cannot be fixed after "
                f"`import vulcan3`: either drop these entries or set "
                f"$VULCAN3_NETWORK to a network containing them before the "
                f"first import."
            )

    # Master indexes every bottom pin into the species list (op.py:1435).
    unknown_bot = [sp for sp in cfg.use_fix_sp_bot if sp not in species]
    if unknown_bot:
        errors.append(f"use_fix_sp_bot entries {unknown_bot} are not in the network {cfg.network!r}; remove them.")

    # A user H2 bottom pin skips the automatic one and both its lookups (op.py:2935).
    if bool(cfg.use_fix_H2He) and "H2" not in cfg.use_fix_sp_bot:
        for sp in ("H2", "He"):
            if sp not in species:
                errors.append(f"use_fix_H2He=True requires {sp!r} in the network; got species list without it.")

    if bool(cfg.use_atom_conservation):
        from . import composition as _composition  # the import-time tables the reservoirs index

        errors.extend(_composition.reservoir_errors(cfg.atom_reservoirs, list(cfg.atom_list)))

    if cfg.ini_mix == "const_mix":
        for sp in cfg.const_mix:
            if sp not in species:
                errors.append(
                    f"const_mix key {sp!r} is not a species of the loaded "
                    "network. Inert/background gases without network "
                    "reactions are not supported; VULCAN-master fails on "
                    "the same configuration (build_atm.ini_y calls "
                    "species.index(sp) unconditionally, e.g. its shipped "
                    "Earth example crashes on 'Ar'). Remove the key or use "
                    "a network that contains the species."
                )

    errors.extend(_validate_condensation(cfg))
    errors.extend(_validate_condensation_network(cfg, chem_funs.NETWORK))
    errors.extend(_validate_diffusion_flags(cfg))

    for label, rel_path in _required_paths(cfg):
        if not rel_path:
            errors.append(f"{label} is unset.")
            continue
        if not resolve_data_path(rel_path).exists():
            errors.append(f"{label}={rel_path!r} does not exist in the current directory or the package data.")

    errors.extend(_validate_network_assets(cfg))
    errors.extend(_validate_abundance_preset(cfg))
    errors.extend(_validate_numerical_bounds(cfg))
    errors.extend(_validate_open_column(cfg))

    # Plots run during or after the solve; refuse a plot request that would fail there.
    if cfg.use_plot_end or cfg.use_plot_evo or cfg.use_live_plot:
        if importlib.util.find_spec("matplotlib") is None:
            errors.append("use_plot_end / use_plot_evo / use_live_plot need matplotlib: pip install 'vulcan3[plot]'.")
        plot_spec = list(cfg.plot_spec)
        missing = [sp for sp in plot_spec if sp not in species]
        if not plot_spec or missing:
            errors.append(f"plot_spec {plot_spec} must list species of the network; not in it: {missing}.")

    if errors:
        raise RuntimeConfigError(_HEADER + "\n- ".join(errors))


def rate_temp_range_exposure(net: Network, Tco: jnp.ndarray) -> dict:
    """Count thermal rows evaluated outside their documented T ranges on `Tco`.

    Advisory only (no rate is altered). For consumers: jwst-transit-authority's `forward.run_model` calls it.

    Coverage per row is the UNION of its documented ranges (lenient: a
    Lindemann row's k0 and k_inf windows are OR'd, so this undercounts).
    A bare measurement temperature parses as a degenerate (T, T) range, so
    room-temperature-only rates count as out-of-range on hot profiles
    rather than hiding in the no-range bucket.

    Parameters
    ----------
    net : Network
        The parsed network, with its documented T ranges.
    Tco : jnp.ndarray [nz]
        Layer temperature, K.

    Returns
    -------
    dict of str to int
        Row counts: `thermal_rows`, `no_range`, `any_outside` (some layer outside) and `all_outside` (every layer).
    """
    T = np.asarray(Tco, dtype=np.float64)
    no_range = any_outside = all_outside = 0
    for ranges in (net.temp_ranges or {}).values():
        if not ranges:
            no_range += 1
            continue
        covered = np.zeros(T.shape, dtype=bool)
        for lo, hi in ranges:
            covered |= (T >= lo) & (T <= hi)
        n_out = int(np.count_nonzero(~covered))
        if n_out:
            any_outside += 1
            if n_out == T.size:
                all_outside += 1
    return {
        "thermal_rows": len(net.temp_ranges or {}),
        "no_range": no_range,
        "any_outside": any_outside,
        "all_outside": all_outside,
    }
