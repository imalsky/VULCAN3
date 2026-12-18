"""YAML-backed configuration for VULCAN3.

The config surface is authored as YAML. Canonical configs ship inside the
package (``vulcan3/configs/*.yaml``) and are overridable by a ``./configs/``
directory in the current working directory (CWD-first), so a run can be tuned
locally without editing packaged files.

A config file is complete: ``load_config(name_or_path, **overrides)`` refuses a
file that omits a key, and never fills one from another file. The packaged
``default.yaml`` (HD 189733 b) is the template for a new case and the list of
keys; ``default_config()`` loads it once, at the first ``import vulcan3``.
"""

from __future__ import annotations

import copy
import functools
import logging
import math
import numbers
import re
import sys
import types
import warnings
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from . import _settings
from ._paths import resolve_data_path

if TYPE_CHECKING:
    import os
    from collections.abc import Callable

__all__ = [
    "DT_MAX_S",
    "REPAIR_ABS_FLOOR",
    "Config",
    "default_config",
    "dump_config",
    "load_config",
    "validate_overrides",
]


class _StrictLoader(yaml.SafeLoader):
    """Strict YAML loader for config files.

    Two departures from ``yaml.safe_load``, both to fail loudly instead of
    silently doing the wrong thing:

    1. Scientific notation with no dot or no exponent sign (``1e22``,
       ``5.0e21``, ``1e-14``) parses as a float. Stock PyYAML (YAML 1.1 core
       schema) treats these as *strings*, which would silently poison numeric
       knobs a user hand-authors in a ``./configs`` override.
    2. Duplicate keys raise instead of last-wins.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate config key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


# Float regex extended with the `1e22` (no dot / unsigned exponent) form.
_FLOAT_RE = re.compile(
    r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?\.[0-9][0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
    re.VERBOSE,
)
_StrictLoader.add_implicit_resolver("tag:yaml.org,2002:float", _FLOAT_RE, list("-+0123456789."))

# Import-frozen knobs (read at the first `import vulcan3`): each honors an
# environment override so a non-default network / atom set / composition / conservation setting can be
# selected before import. `com_file` is overridable for symmetry.
_FROZEN_ENV = {
    "network": "VULCAN3_NETWORK",
    "atom_list": "VULCAN3_ATOM_LIST",
    "com_file": "VULCAN3_COM_FILE",
    "use_atom_conservation": "VULCAN3_ATOM_CONSERVATION",
    "atom_reservoirs": "VULCAN3_ATOM_RESERVOIRS",
}

_settings.refuse_old_prefix()

logger = logging.getLogger(__name__)

# Largest step the Ros2 stage repair (jax_step._repair_stage) can resolve;
# its correction system is as singular as the stage system by 1e17 s.
DT_MAX_S = 1.0e15
# Smallest stage element defect the repair corrects, as a fraction of the
# layer number density (times c0); real leaks sit >= 1e-7.
REPAIR_ABS_FLOOR = 1.0e-11
# dt_max = runtime * 1e-5 (vulcan_cfg.py:136); the photo-frequency switch
# threshold is 10 * yconv_min (op.py:819).
_DT_MAX_RUNTIME_FRAC = 1e-5
_PHOTO_SWITCH_LONGDY_FACTOR = 10.0
# Values that are functions of other knobs, as VULCAN 2's vulcan_cfg.py writes them (`dt_max = runtime*1e-5`).
# A file may leave them out; a value in the file or an override wins. These three are the only keys a file may omit.
_DERIVED: tuple[tuple[str, Callable[[dict[str, Any]], Any]], ...] = (
    ("dt_max", lambda d: min(d["runtime"] * _DT_MAX_RUNTIME_FRAC, DT_MAX_S)),
    ("photo_switch_longdy_thresh", lambda d: d["yconv_min"] * _PHOTO_SWITCH_LONGDY_FACTOR),
    ("para_anaTP", lambda d: copy.deepcopy(d["para_warm"])),
)

# Retired keys: refused with a remedy instead of merged as inert attributes
# (tools/audit_master_parity.py reads the names).
_REMOVED_KEYS: dict[str, str] = {
    "nega_cut": (
        "every finite negative is zeroed and counted, as VULCAN 2 does, and a step is rejected only when a populated "
        'gas goes negative (notes "Parity ledger", C29); remove the key'
    ),
    "gs": (
        "gravity is derived as G*Mp/Rp**2; set `Mp` (planet mass, g) and `Rp` (planet radius, cm) and remove the key"
    ),
    "fix_species_time": ("the fix_species pin starts at `stop_conden_time`; set that and remove the key"),
    "use_print_delta": ("no per-step delta print; use `use_print_prog` and remove the key"),
    "fastchem_met_scale": (
        "the equilibrium seed carries only the network's own elements; set "
        "`<X>_H` for the elements of `atom_list` or pick another "
        "`fastchem_solar_abundance_file`, and remove the key"
    ),
    **dict.fromkeys(
        ("use_conv_stall", "conv_stall_window"),
        "a run ends on the convergence certificate or a cap; remove the key",
    ),
    "report_column_atom_loss": (
        "the element-budget term (`element_budget_tol`) checks the "
        "operator-weighted column on every run and `ini_abun.column_atoms` "
        "computes it; remove the key"
    ),
    **dict.fromkeys(
        ("use_pi_controller", "pi_controller_alpha", "pi_controller_beta"),
        "the master-faithful I-controller is the only dt control; remove the key",
    ),
    "use_allFC_ele": ("the equilibrium seed carries only the network's own elements; remove the key"),
    "wall_clock_max": ("a run ends on the convergence certificate, `count_max` or `runtime`; remove the key"),
    "use_chunked_runner": ("the CLI always runs in chunks; from Python call `integ(rs, chunk=N)`; remove the key"),
    "ode_solver": "Ros2 is the only solver; remove the key",
    "use_fix_all_bot": (
        "VULCAN 2 never selects the all-species bottom pin (op.py:3080-3088); "
        "pin species with `use_fix_sp_bot` and remove the key"
    ),
    "gibbs_text": ("reverse rates read thermo/NASA9/<species>.txt (gibbs.py); remove the key"),
    "O_sequestered_frac": "use sequestered_frac: {O: f}, a fraction per element, and remove the key",
}


# Master's display-only keys (flux plot, movies, text output). They change
# nothing in a run, so a master-style config warns and drops them instead of
# failing.
_IGNORED_KEYS = frozenset(
    (
        "movie_dir",
        "plot_TP",
        "use_live_flux",
        "use_save_movie",
        "use_flux_movie",
        "plot_height",
        "use_PIL",
        "save_movie_rate",
        "y_time_freq",
        "output_humanread",
        "use_shark",
    )
)


# `<X>_H` elemental ratios: default.yaml declares the shipped elements; a
# network carrying another element (P, Na, ...) reads its own `<X>_H`.
# runtime_validation refuses a symbol the composition table does not have.
_ELEMENT_RATIO_KEY = re.compile(r"[A-Z][a-z]?_H")


@functools.cache
def _known_config_keys() -> frozenset[str]:
    """Return the accepted config keys: the template's, which every file states, and the derived ones.

    Read raw (not via ``load_config``) so building the key list cannot recurse through validation.
    """
    return frozenset(_packaged_template()) | {name for name, _ in _DERIVED}


@functools.cache
def _packaged_template() -> dict[str, Any]:
    """Return the packaged ``default.yaml``, read raw once.

    It is the list of keys a config file states and the type of each flag. It is never a source of values for
    another file.
    """
    pkg = resources.files("vulcan3").joinpath("configs", "default.yaml")
    template: dict[str, Any] = yaml.load(pkg.read_text(), Loader=_StrictLoader)
    return template


def _refuse_missing_keys(raw: dict[str, Any], source: str) -> None:
    """Refuse a config file that omits a key of the template: no key takes a value the file does not state."""
    missing = sorted(set(_packaged_template()) - set(raw))
    if missing:
        raise ValueError(
            f"{source}: omits config key(s) {missing}. A config file states every key; none has a default value. "
            "Copy the key(s) from vulcan3/configs/default.yaml, the template, and set them for this case."
        )


def _validate_keys(d: dict[str, Any], source: str) -> list[str]:
    """Reject removed or unknown config keys before they silently do nothing.

    Warn about display-only keys and return them for the caller to drop.
    """
    removed = sorted(k for k in d if k in _REMOVED_KEYS)
    if removed:
        detail = "; ".join(f"`{k}` -- {_REMOVED_KEYS[k]}" for k in removed)
        raise ValueError(f"{source}: uses removed config key(s): {detail}.")
    ignored = sorted(k for k in d if k in _IGNORED_KEYS)
    if ignored:
        warnings.warn(
            f"{source}: ignoring display-only key(s) {ignored}; they do nothing in VULCAN3.",
            stacklevel=3,
        )
    unknown = sorted(k for k in set(d) - _known_config_keys() - _IGNORED_KEYS if not _ELEMENT_RATIO_KEY.fullmatch(k))
    if unknown:
        raise ValueError(
            f"{source}: unknown config key(s) {unknown}. Every knob is declared in "
            "vulcan3/configs/default.yaml -- check for a typo or a renamed knob."
        )
    return ignored


def validate_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    """Refuse removed or unknown keys in an override dict, and return it with each flag as ``load_config`` loads it.

    For a caller that applies the dict to a loaded Config with ``setattr`` (which checks nothing): apply the returned
    dict, whose 0 / 1 flags are bools. Display-only keys are refused here: setattr would apply them, and code has no
    reason to pass one.

    Parameters
    ----------
    overrides : dict of str to Any
        Config key to value.

    Returns
    -------
    dict of str to Any
        A copy of `overrides` with each 0 / 1 flag as a bool.

    Raises
    ------
    ValueError
        If a key is display-only, removed or unknown, or a flag is neither a bool nor 0 / 1.
    """
    ignored = sorted(set(overrides) & _IGNORED_KEYS)
    if ignored:
        raise ValueError(f"config overrides: display-only key(s) {ignored} do nothing in VULCAN3; remove them.")
    _validate_keys(overrides, "config overrides")
    coerced = dict(overrides)
    _coerce_flags(coerced, "config overrides")
    return coerced


class Config(types.SimpleNamespace):
    """Free-attribute config namespace (attribute access like master's ``vulcan_cfg``)."""


def _read_text(name_or_path: str | os.PathLike) -> str:
    """Resolve a config reference to YAML text.

    Resolution order: an explicit path or ``*.yaml``/``*.yml`` file; else a bare
    name resolved CWD-first (``./configs/<name>.yaml``) then from the packaged
    ``vulcan3/configs/<name>.yaml``. A directory of that name is not a config file, so it does not stop the lookup.
    """
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") or p.is_file():
        if not p.is_file():
            raise FileNotFoundError(f"config file not found: {name_or_path}")
        return p.read_text()

    fname = f"{name_or_path}.yaml"
    cwd = Path.cwd() / "configs" / fname
    if cwd.is_file():
        return cwd.read_text()

    pkg = resources.files("vulcan3").joinpath("configs", fname)
    if pkg.is_file():
        return pkg.read_text()

    raise FileNotFoundError(
        f"no config named {name_or_path!r}: looked for ./configs/{fname} and the packaged vulcan3/configs/{fname}."
    )


def frozen_env_text(key: str, value: Any) -> str:
    """Write an import-frozen knob's value as its ``$VULCAN3_*`` text: `H,O,C`, `H:H2,O:H2O`, `1` / `0` or a path."""
    if key == "atom_list":
        return ",".join(str(a) for a in value)
    if key == "atom_reservoirs":
        return ",".join(f"{atom}:{sp}" for atom, sp in value.items())
    if key == "use_atom_conservation":
        return "1" if value else "0"
    return str(value)


def _parse_frozen_env(key: str, text: str) -> Any:
    """Read a ``$VULCAN3_*`` text back into the knob's value (the inverse of `frozen_env_text`)."""
    if key == "atom_list":
        return [s for s in text.split(",") if s]
    if key == "atom_reservoirs":
        pairs = [item.split(":") for item in text.split(",") if item]
        if any(len(p) != 2 or not all(p) for p in pairs):
            raise ValueError(f"${_FROZEN_ENV[key]}={text!r} must read as H:H2,O:H2O,... (element:species pairs).")
        return {p[0]: p[1] for p in pairs}
    if key == "use_atom_conservation":
        if text not in ("0", "1"):
            raise ValueError(f"${_FROZEN_ENV[key]}={text!r} must be 1 (on) or 0 (off).")
        return text == "1"
    return text


def _same_frozen_value(key: str, named: Any, selected: Any) -> bool:
    """Compare a file's import-frozen value with the environment's: a list, mapping or flag, or a path as resolved."""
    if key in ("atom_list", "atom_reservoirs", "use_atom_conservation"):
        return bool(named == selected)
    return bool(Path(resolve_data_path(str(named))).resolve() == Path(resolve_data_path(str(selected))).resolve())


def _apply_frozen_env(d: dict[str, Any], source: str, *, chosen_by_caller: bool) -> None:
    """Replace the import-frozen knobs with ``$VULCAN3_*`` (env wins).

    Log a warning for each knob the config file names with another value. The packaged ``default.yaml`` is not a
    choice the caller made, so its load (``default_config()`` at the first import) logs nothing.
    """
    for key, env in _FROZEN_ENV.items():
        val = _settings.frozen_override(env)
        if val is None:
            continue
        selected = _parse_frozen_env(key, val)
        if chosen_by_caller and not _same_frozen_value(key, d[key], selected):
            logger.warning(
                "%s names %s %r; $%s selects %r, which this process runs.", source, key, d[key], env, selected
            )
        d[key] = selected


def _coerce_flags(d: dict[str, Any], source: str) -> None:
    """Load each flag (a knob that is a bool in the template) as a bool: VULCAN 2 tests `== True`, so 1 is on.

    Setup tests `is True` and the runner truthiness, so a flag left as an int would take both branches.
    """
    for key, template_value in _packaged_template().items():
        if isinstance(template_value, bool) and key in d and not isinstance(d[key], bool):
            value = d[key]
            if not (isinstance(value, (numbers.Integral, np.bool_)) and value in (0, 1)):
                raise ValueError(f"{source}: {key}={value!r} must be true or false (or 0 / 1).")
            d[key] = bool(value)


def _resolve_derived(d: dict[str, Any]) -> None:
    """Fill derived values that are absent, refuse one stated as null, and normalize a couple of types."""
    for key, fn in _DERIVED:
        if key not in d:
            d[key] = fn(d)
        elif d[key] is None:
            raise ValueError(f"config key {key!r} is null: state a value, or leave the key out so it is derived.")
    count_max = d.get("count_max")
    if (
        isinstance(count_max, (int, float, np.integer))
        and not isinstance(count_max, bool)
        and math.isfinite(count_max)
        and count_max == int(count_max)
    ):
        # Accept scientific-notation literals (e.g. 1e4) as an integer step cap; `validate_runtime_config` refuses
        # any other float (.inf, 1.5) or a boolean, naming the key.
        d["count_max"] = int(count_max)


def load_config(name_or_path: str | os.PathLike = "default", /, **overrides: Any) -> Config:
    """Load a complete YAML config, apply env + caller overrides, resolve derived values.

    Parameters
    ----------
    name_or_path : str or os.PathLike
        A bare name (``"default"``, ``"W39b"``; resolved CWD-first then
        packaged) or an explicit path to a ``.yaml`` file. The file states every
        key of the packaged ``default.yaml``; only the derived keys may be left out.
    **overrides : Any
        Attribute overrides applied after the YAML (and after the frozen-env
        fold), before derived resolution.

    Returns
    -------
    Config
        The full runtime attribute surface.

    Raises
    ------
    ValueError
        If the file does not parse to a mapping, omits a key, names a removed or unknown key, a flag is neither a
        bool nor 0 / 1, or a derived key is null.
    """
    raw = yaml.load(_read_text(name_or_path), Loader=_StrictLoader)
    if not isinstance(raw, dict):
        raise ValueError(  # noqa: TRY004 (a bad file, not a bad argument)
            f"config {name_or_path!r} did not parse to a mapping."
        )
    source = f"config {name_or_path!r}"
    _refuse_missing_keys(raw, source)
    d: dict[str, Any] = dict(raw)
    is_template = str(name_or_path) == "default" and raw == _packaged_template()
    _apply_frozen_env(d, source, chosen_by_caller=not is_template)
    d.update(overrides)
    for key in _validate_keys(d, source):
        del d[key]
    _coerce_flags(d, source)
    _resolve_derived(d)
    return Config(**d)


def dump_config(cfg: Config, path: str | os.PathLike) -> None:
    """Write a resolved Config back to YAML so a run can be reproduced exactly.

    Re-loading the file with ``load_config`` reconstructs the same config values. A derived key (``_DERIVED``) is
    written only when its value was set by hand; one that follows from the other keys is left out and named in a
    comment, so an edit to the key it follows from takes effect on the next load. The first line is a comment naming
    the solver and the right-hand-side form of the writing process; a reader sets both in its own environment, and
    the input files a path names are not recorded.

    Parameters
    ----------
    cfg : Config
        The resolved config.
    path : str or os.PathLike
        The YAML file to write.
    """
    d = {k: v for k, v in vars(cfg).items() if not k.startswith("_") and not callable(v)}
    # The solver and the right-hand-side form are process settings, not config keys: recorded as a comment, so the file
    # still loads. Both freeze when their module loads, so the loaded choice is named where there is one.
    step, rhs = sys.modules.get("vulcan3.jax_step"), sys.modules.get("vulcan3.make_chem_funs")
    solver = step._SOLVER if step is not None else _settings.solver()
    chem_rhs = rhs.CHEM_RHS_IMPL if rhs is not None else _settings.chem_rhs()
    header = f"# written with VULCAN3_SOLVER={solver} VULCAN3_CHEM_RHS={chem_rhs}\n"
    followed = {key: d.pop(key) for key, derive in _DERIVED if key in d and d[key] == derive(d)}
    if followed:
        header += "# derived from the keys below on load, so not stored: "
        header += "; ".join(f"{key} = {value!r}" for key, value in followed.items()) + "\n"
    Path(path).write_text(header + yaml.safe_dump(d, sort_keys=False, default_flow_style=False, width=100))


@functools.cache
def default_config() -> Config:
    """Return the process-wide default Config (loaded once from ``configs/default.yaml``, the HD 189733 b case).

    Resolves the import-frozen knobs, folding any ``$VULCAN3_*`` overrides,
    at the first ``import vulcan3``. Cached: the same object is returned every
    call, so ``state._cfg_overlay`` can identity-compare against it for its
    no-op fast path.
    """
    return load_config("default")
