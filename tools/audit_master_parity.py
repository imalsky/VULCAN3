"""Audit VULCAN-JAX HD189 parity against a VULCAN-master checkout.

The JAX side is loaded from its YAML config (``configs/HD189.yaml`` via
``config.load_config``); the master side keeps its
``cfg_examples/vulcan_cfg_HD189.py``. The acceptance target is scientific
parity, not byte-for-byte config parity: JAX's own solver tuning and the
vm_branch defaults are expected to differ (see ``INTENTIONAL_JAX_DELTAS``), so
the audit reports only unintended drift on the remaining physics keys, the
Mp/Rp-derived gravity, and the vendored runtime data.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

_ORACLE_FAMILY = "vulcan2_ncho"

# Gravity is authored as Mp/Rp on the JAX side and lands 1 ULP from master's gs; compare
# it to master's explicit `gs` with a relative tolerance, not exact equality.
_GRAVITY_RTOL = 1e-9


# Shared keys where VULCAN-JAX intentionally differs from master:
#   top/bot_BC_flux_file -- master's atm/BC_top.txt / BC_bot.txt ship in
#                    neither tree; the flags are off, so JAX carries null.
INTENTIONAL_JAX_DELTAS = {
    "top_BC_flux_file",
    "bot_BC_flux_file",
    "dt_max",  # capped at config.DT_MAX_S = 1e15 s; master derives 1e17
    # 1e-15 s against master's 1e-14: a floor above the step the error estimate accepts on a fast species (S4) freezes
    # the run once a force-accept keeps the state (notes "Parity ledger")
    "dt_min",
}

# Rows VULCAN-JAX removes or rewrites because their low-temperature reverse rate
# exceeds the collision limit (science_sources.yaml low_t_reverse_rates), plus
# upstream's own later fixes 39f1906 / a68d715. Removing rows renumbers the id
# column, so files carrying these are compared row by row (ids ignored).
_LOW_T_REVERSE_ROWS = (
    "NH3 + CH -> NH2 + CH2",
    "NCO + HCN -> HNCO + CN",
    "CN + HNCO -> HCN + NCO",
    "S + CN -> N + CS",
    "N + CS -> S + CN",
    "HNCO + M -> H + NCO",
)
# Rows corrected or added in the two networks that carry them (science_sources.yaml earth_peroxy_rates).
_PEROXY_ROWS = ("HO2 + HO2", "OH + OH + M")
# Composition rows whose mass disagrees with the file's own atomic masses
# (sulfur_compose_masses): CS, CS2, COS, HCS ("CS " also matches "HCS ").
# Network files carrying master's CH2CN + H + M correction (k0 1.00E-29,
# k_inf 1.00E-10), which master applied to NCHO only; any other
# differing line fails.
KNOWN_THERMO_DIVERGENCES: dict[str, tuple[str, ...]] = {
    # Upstream lists NH3 condensate as 16.023 g/mol; the corrected value is
    # 17.031 g/mol. Only that species row may differ in all_compose.txt.
    "all_compose.txt": ("NH3_l_s", "CS ", "CS2 ", "COS "),
    "SNCHO_photo_network.txt": ("CH2CN + H + M -> CH3CN + M", *_LOW_T_REVERSE_ROWS),
    "SNCHO_photo_network_C3.txt": ("CH2CN + H + M -> CH3CN + M", *_LOW_T_REVERSE_ROWS),
    "SNCHO_DMS_photo_network_Tsai2024.txt": ("CH2CN + H + M -> CH3CN + M", *_LOW_T_REVERSE_ROWS),
    "NCHO_photo_network.txt": _LOW_T_REVERSE_ROWS,
    "NCHO_photo_network_lowT_Jupiter.txt": _LOW_T_REVERSE_ROWS,
    "NCHO_photo_network_lowT.txt": _LOW_T_REVERSE_ROWS,
    "SNCHO_photo_network_2024.txt": _LOW_T_REVERSE_ROWS,
    "SNCHO_full_photo_network.txt": ("HNCO + M -> H + NCO",),  # one_sided_m
    "NCHO_earth_photo_network.txt": ("CH3 + O2 + M", "O_1 + CO -> CO2", *_PEROXY_ROWS, *_LOW_T_REVERSE_ROWS),
    "PHO_full_photo_network.txt": ("PH3 + M", "H + PH2 + M", "H + PH + M", *_PEROXY_ROWS),  # pho_lee2024_rates
}

# eps Eri flux: master's sflux-epseri.txt is low by R_star^4 because the formula
# at atm/make_spectra_in_nm.py:25 multiplies by R_star where it should divide; JAX
# ships the corrected file. Wavelengths must match and every flux ratio must sit at
# this factor within _SFLUX_RATIO_RTOL (the files' 3-significant-figure rounding).
EPS_ERI_RSTAR_RSUN = 0.735  # upstream atm/make_spectra_in_nm.py:7
_SFLUX_RATIO_RTOL = 1e-2
KNOWN_SFLUX_RESCALES: dict[str, float] = {
    "sflux-epseri.txt": EPS_ERI_RSTAR_RSUN**-4,
}

UI_OUTPUT_KEYS = {
    "output_dir",
    "out_name",
    "save_evolution",
    "save_evo_frq",
    "print_prog_num",
    "use_plot_end",
    "use_plot_evo",
    "plot_dir",
    "plot_spec",
    "use_live_plot",
    "live_plot_frq",
}

IGNORED_RUNTIME_FILENAMES = {".DS_Store"}
# .md files are docs, not runtime data (master carries two thermo READMEs).
IGNORED_RUNTIME_SUFFIXES = {".py", ".pyc", ".md"}


def _is_data_value(value: Any) -> bool:
    """Return True for cfg values that can be compared directly."""
    return isinstance(value, (str, int, float, bool, list, tuple, dict, type(None)))


def _load_cfg(path: Path) -> dict[str, Any]:
    """Execute a VULCAN cfg and return its public literal data attributes."""
    raw = runpy.run_path(str(path))
    return {key: value for key, value in raw.items() if not key.startswith("_") and _is_data_value(value)}


def _same_value(lhs: Any, rhs: Any) -> bool:
    """Compare scalar and container cfg values exactly."""
    if isinstance(lhs, float) or isinstance(rhs, float):
        return float(lhs) == float(rhs)
    return lhs == rhs


def _sha256(path: Path) -> str:
    """Return the SHA-256 hash for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_files(root: Path) -> dict[Path, str]:
    """Return relative non-code runtime-data paths and hashes under root."""
    files: dict[Path, str] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts:
            continue
        if path.name in IGNORED_RUNTIME_FILENAMES:
            continue
        if path.suffix in IGNORED_RUNTIME_SUFFIXES:
            continue
        files[path.relative_to(root)] = _sha256(path)
    return files


def _compare_cfgs(master_cfg: Path) -> list[str]:
    """Compare master HD189 physics config against the JAX HD189 config (YAML)."""
    from vulcan3.atm_setup import surface_gravity
    from vulcan3.config import load_config

    errors: list[str] = []
    master = _load_cfg(master_cfg)
    jax_cfg = load_config("HD189")
    jax = {key: value for key, value in vars(jax_cfg).items() if not key.startswith("_") and _is_data_value(value)}
    ignored = UI_OUTPUT_KEYS | INTENTIONAL_JAX_DELTAS

    # Shared keys (physics + numerics) must match, except UI and the documented
    # intentional deltas.
    for key in sorted(set(master) & set(jax)):
        if key in ignored:
            continue
        if not _same_value(master[key], jax[key]):
            errors.append(f"cfg mismatch {key}: master={master[key]!r}, jax={jax[key]!r}")

    # JAX derives gs from Mp/Rp; verify it reproduces master's explicit gs
    # (it lands 1 ULP from 2140, hence a relative tolerance).
    if "gs" in master:
        try:
            jax_gs = surface_gravity(jax_cfg)
        except Exception as exc:  # aggregated audit: record it, keep checking
            errors.append(f"JAX surface_gravity(HD189) failed: {exc!r}")
        else:
            if not math.isclose(float(master["gs"]), jax_gs, rel_tol=_GRAVITY_RTOL):
                errors.append(f"gravity mismatch: master gs={master['gs']!r}, jax G*Mp/Rp^2={jax_gs!r}")

    # Master keys absent in JAX are drift, except config._REMOVED_KEYS (gs
    # among them: JAX derives it from Mp/Rp) and the display-only keys JAX
    # drops (config._IGNORED_KEYS).
    from vulcan3.config import _IGNORED_KEYS, _REMOVED_KEYS

    missing_in_jax = sorted(set(master) - set(jax) - UI_OUTPUT_KEYS - set(_REMOVED_KEYS) - _IGNORED_KEYS)
    if missing_in_jax:
        errors.append(f"JAX cfg missing master keys: {missing_in_jax}")
    return errors


def _paired_lines(master_path: Path, jax_path: Path) -> tuple[list[str], list[tuple[int, tuple[str, str]]]]:
    """Return the line-count error, or no error and the numbered line pairs."""
    master_lines = master_path.read_text().splitlines()
    jax_lines = jax_path.read_text().splitlines()
    if len(master_lines) != len(jax_lines):
        return [f"line-count drift ({len(master_lines)} master vs {len(jax_lines)} jax)"], []
    return [], list(enumerate(zip(master_lines, jax_lines, strict=False), start=1))


def _known_divergence_only(master_path: Path, jax_path: Path, reactions: tuple[str, ...]) -> list[str]:
    """Return errors for any line drift NOT covered by the allowlisted reactions.

    A vendored network file may intentionally diverge from master on a known set
    of reaction lines (e.g. a typo fix master applied unevenly). Every *other*
    differing line is real drift and is reported.
    """
    errors, pairs = _paired_lines(master_path, jax_path)
    if errors or "network" in jax_path.name:  # a network: rows compared with ids ignored (rows removed renumber them)
        return _known_row_divergence_only(master_path, jax_path, reactions)
    for lineno, (m_line, j_line) in pairs:
        if m_line == j_line:
            continue
        if any(rx in m_line or rx in j_line for rx in reactions):
            continue  # known, documented divergence
        errors.append(f"unexpected drift at line {lineno}: master={m_line!r}, jax={j_line!r}")
    return errors


_ROW = re.compile(r"^\s*(\d+)?\s*\[(.*?)\](.*)$")


def _items(path: Path) -> list[tuple[str, ...]]:
    """Return the file as a sequence of ("row", equation, rest) and ("text", line) items, in file order.

    Ids and the equation's spacing are normalised, and lines marked `VULCAN-JAX:` are dropped.
    """
    items = []
    for line in path.read_text().splitlines():
        m = None if line.lstrip().startswith("#") else _ROW.match(line)
        if m:
            items.append(("row", " ".join(m.group(2).split()), " ".join(m.group(3).split())))
        elif "VULCAN-JAX:" not in line:
            items.append(("text", line))
    return items


def _known_row_divergence_only(master_path: Path, jax_path: Path, reactions: tuple[str, ...]) -> list[str]:
    """Outside the allowlisted reactions, every row and every other line must agree, in the same order.

    The order catches a moved section heading. The allowlisted rows themselves are not compared here:
    their exact text is guarded by the file's sha256 pin in tests/science_sources.yaml.
    """
    keep = lambda items: [i for i in items if not (i[0] == "row" and any(rx in i[1] for rx in reactions))]  # noqa: E731 (a one-line predicate, used once)
    if keep(_items(master_path)) != keep(_items(jax_path)):
        return ["rows or lines differ outside the known divergences"]
    return []


def _known_sflux_rescale_only(master_path: Path, jax_path: Path, factor: float) -> list[str]:
    """Return errors unless jax differs from master by exactly the flux rescale.

    Wavelength fields must be byte-identical; every flux ratio jax/master must
    match ``factor`` within the 3-significant-figure rounding of the file format
    (``_SFLUX_RATIO_RTOL``). Anything else is real drift and is reported.
    """
    errors, pairs = _paired_lines(master_path, jax_path)
    for lineno, (m_line, j_line) in pairs:
        if m_line.startswith("#") or j_line.startswith("#"):
            if m_line != j_line:
                errors.append(f"header drift at line {lineno}")
            continue
        m_parts, j_parts = m_line.split(), j_line.split()
        if len(m_parts) != 2 or len(j_parts) != 2 or m_parts[0] != j_parts[0]:
            errors.append(f"wavelength/format drift at line {lineno}")
            continue
        m_flux, j_flux = float(m_parts[1]), float(j_parts[1])
        if m_flux <= 0 or abs(j_flux / m_flux - factor) > _SFLUX_RATIO_RTOL * factor:
            errors.append(
                f"flux drift at line {lineno}: ratio {j_flux / m_flux:.6g} vs documented rescale {factor:.6g}"
            )
    return errors


def _load_supported_inputs() -> dict:
    """Return the curated file list from tests/science_sources.yaml (required)."""
    import yaml

    p = Path(__file__).resolve().parent.parent / "tests" / "science_sources.yaml"
    return yaml.safe_load(p.read_text()).get("supported_inputs", {}) or {}


def _check_supported_inputs(jax_root: Path) -> list[str]:
    """Every manifest-listed vendored input must exist with its recorded hash."""
    errors: list[str] = []
    for rel, spec in sorted(_load_supported_inputs().items()):
        p = jax_root / rel
        if not p.is_file():
            errors.append(f"supported input missing from this checkout: {rel}")
            continue
        got = _sha256(p)
        want = spec.get("sha256")
        if want and got != want:
            errors.append(
                f"{rel}: sha256 {got[:16]}... does not match the manifest's "
                f"{want[:16]}... -- a vendored scientific input changed. If "
                "that was deliberate, update tests/science_sources.yaml and "
                "re-measure anything that depends on it."
            )
    return errors


def _compare_runtime_data(master_root: Path, jax_root: Path) -> list[str]:
    """Compare the vendored files in `supported_inputs` pinned to vulcan2_ncho.

    KNOWN_THERMO_DIVERGENCES files may differ on their listed reactions,
    KNOWN_SFLUX_RESCALES files by their factor; anything else fails. A supported file the oracle
    lacks is an error; a file only the oracle has is not.
    """
    errors: list[str] = []
    by_dir: dict[str, set[Path]] = {}
    for rel, spec in _load_supported_inputs().items():
        parts = Path(rel).parts
        if spec.get("oracle") == "vulcan2_ncho" and parts[0] in ("atm", "thermo"):
            by_dir.setdefault(parts[0], set()).add(Path(*parts[1:]))

    for rel_dir in ("atm", "thermo"):
        master_files = _runtime_files(master_root / rel_dir)
        jax_files = _runtime_files(jax_root / rel_dir)
        scope = by_dir.get(rel_dir, set())
        master_keys = set(master_files) & scope
        jax_keys = set(jax_files) & scope
        missing_from_oracle = scope - set(master_files)
        if missing_from_oracle:
            errors.append(
                f"{rel_dir}: the oracle does not carry supported input(s) "
                f"{sorted(str(p) for p in missing_from_oracle)} -- this "
                "port claims to carry them faithfully, so parity cannot be "
                "confirmed against this revision"
            )
        for rel_path in sorted(master_keys & jax_keys):
            if master_files[rel_path] == jax_files[rel_path]:
                continue
            known = KNOWN_THERMO_DIVERGENCES.get(rel_path.name)
            rescale = KNOWN_SFLUX_RESCALES.get(rel_path.name)
            if known is not None:
                sub = _known_divergence_only(
                    master_root / rel_dir / rel_path,
                    jax_root / rel_dir / rel_path,
                    known,
                )
                errors.extend(f"{rel_dir}/{rel_path}: {msg}" for msg in sub)
            elif rescale is not None:
                sub = _known_sflux_rescale_only(
                    master_root / rel_dir / rel_path,
                    jax_root / rel_dir / rel_path,
                    rescale,
                )
                errors.extend(f"{rel_dir}/{rel_path}: {msg}" for msg in sub)
            else:
                errors.append(f"{rel_dir}: byte drift in {rel_path}")
    return errors


def _check_oracle_is_pristine(master_root: Path) -> list[str]:
    """Refuse any checkout but a clean clone at the pinned commit: a parity result from anything else cites nothing."""
    import yaml

    manifest = Path(__file__).resolve().parent.parent / "tests" / "science_sources.yaml"
    want = yaml.safe_load(manifest.read_text())["oracles"][_ORACLE_FAMILY]["commit"]
    head = subprocess.run(
        ["git", "-C", str(master_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if head.returncode != 0:
        return [f"{master_root} is not a git checkout ({head.stderr.strip()}): clone it at {want}."]
    if head.stdout.strip() != want:
        return [f"{master_root} is at {head.stdout.strip()}, not the pinned {want} (tests/science_sources.yaml)."]
    status = subprocess.run(
        ["git", "-C", str(master_root), "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout
    if status:
        return [f"{master_root} is dirty, so it is not what the pin names:\n{status}"]
    return []


def audit(master_root: Path, jax_root: Path) -> list[str]:
    """Return all HD189 parity errors against the vulcan2_ncho oracle.

    The manifest pins inputs to different upstream commits, so only the
    vulcan2_ncho inputs are compared.
    """
    # Vendored inputs must match the manifest; this needs no oracle.
    errors: list[str] = list(_check_supported_inputs(jax_root))

    # Refuse a contaminated oracle before comparing anything.
    provenance = _check_oracle_is_pristine(master_root)
    if provenance:
        return errors + provenance

    master_cfg = master_root / "cfg_examples" / "vulcan_cfg_HD189.py"
    if not master_cfg.exists():
        return [*errors, f"missing master HD189 cfg: {master_cfg}"]

    errors.extend(_compare_cfgs(master_cfg))
    errors.extend(_compare_runtime_data(master_root, jax_root))
    return errors


def main(argv: list[str] | None = None) -> int:
    """Run the parity audit CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    # Runtime data (atm/, thermo/) lives under the installed package, not the
    # repo root; the JAX config is loaded by name from configs/*.yaml. Default
    # to the package dir so no explicit --jax-root is needed.
    from vulcan3._paths import PACKAGE_ROOT

    parser.add_argument(
        "--master",
        type=Path,
        default=None,
        help="Path to the VULCAN checkout to audit against; falls back to $VULCAN_MASTER_DIR (a clean pinned clone).",
    )
    parser.add_argument(
        "--jax-root",
        type=Path,
        default=PACKAGE_ROOT,
        help="Path to the VULCAN-JAX package dir (src/vulcan3).",
    )
    args = parser.parse_args(argv)

    master = args.master
    if master is None:
        env_master = os.environ.get("VULCAN_MASTER_DIR")
        if not env_master:
            parser.error(
                "--master is required (or set $VULCAN_MASTER_DIR to a clean "
                "pinned clone of exoclime/VULCAN; see tests/science_sources.yaml)."
            )
        master = Path(env_master)

    errors = audit(master.resolve(), args.jax_root.resolve())
    if errors:
        print("FAIL: HD189 parity audit found drift:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("PASS: VULCAN-JAX HD189 parity audit is clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
