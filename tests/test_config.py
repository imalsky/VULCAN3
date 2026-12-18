"""YAML config loader (`vulcan3.config`).

Covers derived-value resolution, gravity from Mp/Rp, the CWD-first override,
env-frozen knobs, caller overrides, the dt_max cap and the refusal of a file that omits a key.
"""

from __future__ import annotations

import pytest
import yaml

from vulcan3._paths import PACKAGE_ROOT
from vulcan3.atm_setup import surface_gravity
from vulcan3.config import (
    _DT_MAX_RUNTIME_FRAC,
    _ELEMENT_RATIO_KEY,
    DT_MAX_S,
    Config,
    default_config,
    load_config,
    validate_overrides,
)


def _complete_yaml(**changes) -> str:
    """Return the text of a complete config: the template's keys, with `changes` (a None value removes its key)."""
    stated = {**yaml.safe_load((PACKAGE_ROOT / "configs" / "default.yaml").read_text()), **changes}
    return yaml.safe_dump({key: value for key, value in stated.items() if value is not None or key not in changes})


# Surface gravity (cm/s^2) each shipped config must reproduce via g = G*Mp/Rp^2.
_EXPECTED_GS = {
    "default": 2140.0,
    "HD189": 2140.0,
    "HD209": 936.0,
    "W39b": 422.0,
    # Explicit VULCAN 3 preset: HD189 physics, vm_branch numerics.
    "HD189_vulcan3": 2140.0,
    "Earth": 980.0,
    # G Mp / Rp^2 of the external user's Mp 5.162832e28 g and Rp 1.66433376e9 cm.
    "K2-18b": 1243.978491787375,
    # VULCAN 2's example sets gs 2479; Mp is back-solved from it.
    "Jupiter": 2479.0,
}


def test_expected_gs_covers_every_shipped_config():
    """A newly added config must not slip past this file's coverage.

    `_EXPECTED_GS` is hand-maintained; without this check a new
    `configs/*.yaml` would go untested by every parametrized test below.
    """
    shipped = {p.stem for p in (PACKAGE_ROOT / "configs").glob("*.yaml")}
    assert shipped == set(_EXPECTED_GS), (
        "shipped configs and _EXPECTED_GS disagree: "
        f"only on disk {sorted(shipped - set(_EXPECTED_GS))}, "
        f"only in the table {sorted(set(_EXPECTED_GS) - shipped)}"
    )


@pytest.mark.parametrize("name", sorted(_EXPECTED_GS))
def test_shipped_config_loads_and_resolves(name):
    cfg = load_config(name)
    assert isinstance(cfg, Config)

    # Gravity is derived from Mp + Rp; `gs` is not a config attribute.
    assert not hasattr(cfg, "gs")
    assert surface_gravity(cfg) == pytest.approx(_EXPECTED_GS[name], rel=1e-9)

    # Derived values are filled by the loader.
    assert cfg.photo_switch_longdy_thresh == cfg.yconv_min * 10.0
    # No shipped config loosens the column element-budget certificate, except an open column (boundary fluxes, escape,
    # condensation or pins), which has no closed budget to certify and sets it to .inf (CLAUDE.md "Certificates and
    # differentiation").
    open_column = bool(
        cfg.use_botflux
        or cfg.use_topflux
        or cfg.diff_esc
        or cfg.use_fix_sp_bot
        or cfg.use_fix_H2He
        or cfg.fix_species
        or cfg.use_sat_surfaceH2O
        or cfg.use_condense
    )
    assert cfg.element_budget_tol <= 1e-2 or (open_column and cfg.element_budget_tol == float("inf")), name

    # Every shipped file is complete: the template's keys, plus `<X>_H` for an element the template does not carry.
    stated = set(yaml.safe_load((PACKAGE_ROOT / "configs" / f"{name}.yaml").read_text()))
    template = set(yaml.safe_load((PACKAGE_ROOT / "configs" / "default.yaml").read_text()))
    assert template <= stated, f"{name} omits {sorted(template - stated)}"
    assert all(_ELEMENT_RATIO_KEY.fullmatch(key) for key in stated - template), sorted(stated - template)


def test_a_file_that_omits_a_key_is_refused(tmp_path):
    """No key takes a value the file does not state: a file one key short is refused by name, and so is a short file."""
    short = tmp_path / "short.yaml"
    short.write_text(_complete_yaml(step_size_safety=None))
    with pytest.raises(ValueError, match=r"omits config key\(s\) \['step_size_safety'\].*default\.yaml, the template"):
        load_config(short)
    # An override does not stand in for the key the file omits.
    with pytest.raises(ValueError, match=r"omits config key\(s\) \['step_size_safety'\]"):
        load_config(short, step_size_safety=0.9)
    short.write_text("nz: 100\n")
    with pytest.raises(ValueError, match=r"omits config key\(s\)"):
        load_config(short)
    # HD189.yaml is the template's case, stated in full.
    assert vars(load_config("HD189")) == vars(load_config("default"))


def test_overrides_win_over_yaml_and_derived():
    cfg = load_config("default", nz=99, runtime=1.0e19)
    assert cfg.nz == 99
    # dt_max derives from the overridden runtime (derived fills after overrides).
    assert cfg.dt_max == 1.0e19 * _DT_MAX_RUNTIME_FRAC
    # An explicit derived key in the overrides is not clobbered.
    cfg2 = load_config("default", dt_max=123.0)
    assert cfg2.dt_max == 123.0
    with pytest.raises(ValueError, match="'dt_max' is null"):  # a derived key is stated or left out, never null
        load_config("default", dt_max=None)
    assert default_config() is default_config()  # cached singleton


def test_flags_given_as_0_or_1_load_as_booleans(tmp_path):
    """A 0 / 1 flag loads as a bool, from a file or an override; any other non-bool value is refused.

    VULCAN 2 tests `== True`, so 1 is on; setup tests `is True`.
    """
    path = tmp_path / "flags.yaml"
    path.write_text(_complete_yaml(use_ion=1, use_photo=0))
    for cfg in (load_config(path), load_config("default", use_ion=1, use_photo=0)):
        assert cfg.use_ion is True
        assert cfg.use_photo is False
    with pytest.raises(ValueError, match=r"use_condense=2 must be true or false"):
        load_config("default", use_condense=2)
    with pytest.raises(ValueError, match=r"use_solar='yes' must be true or false"):
        load_config("default", use_solar="yes")
    # A caller that applies overrides with setattr gets the same values from validate_overrides.
    assert validate_overrides({"use_solar": 1, "O_H": 0.003}) == {"use_solar": True, "O_H": 0.003}
    with pytest.raises(ValueError, match=r"use_solar=2 must be true or false"):
        validate_overrides({"use_solar": 2})


def test_cwd_configs_override(tmp_path, monkeypatch):
    cfgdir = tmp_path / "configs"
    cfgdir.mkdir()
    # Asserts only that the CWD file is preferred and parsed.
    (cfgdir / "mine.yaml").write_text(
        _complete_yaml(runtime=5.0e19, yconv_min=0.2, save_evo_frq=7, para_warm=[1, 2, 3], count_max=None)
        + "count_max: 1e4\n"
    )
    monkeypatch.chdir(tmp_path)
    cfg = load_config("mine")
    assert cfg.runtime == 5.0e19
    assert cfg.dt_max == 5.0e19 * _DT_MAX_RUNTIME_FRAC  # derived from the CWD file
    assert cfg.count_max == 10000
    assert isinstance(cfg.count_max, int)
    assert cfg.para_anaTP == [1, 2, 3]


def test_loader_refuses_bad_input(tmp_path, monkeypatch):
    """One refusal per failure class.

    A missing config, the removed `gs` knob (migration message, also through `validate_overrides`), an unknown
    override, an unknown key authored in the YAML itself, and duplicate YAML keys. Scientific notation must parse as
    float (the CWD test covers the int case).
    """
    with pytest.raises(FileNotFoundError):
        load_config("no_such_config_name_xyz")
    with pytest.raises(ValueError, match=r"removed config key.*`gs`.*set `Mp`"):
        load_config("W39b", gs=9999.0)
    with pytest.raises(ValueError, match=r"unknown config key.*gss"):
        load_config("W39b", gss=8888.0)
    validate_overrides({"count_max": 5, "yconv_cri": 0.05})
    with pytest.raises(ValueError, match=r"removed config key.*`gs`.*set `Mp`"):
        validate_overrides({"gs": 2140.0})
    cfgdir = tmp_path / "configs"
    cfgdir.mkdir()
    base = _complete_yaml(runtime=None, dt_min=None) + "runtime: 1e22\ndt_min: 1e-14\n"
    (cfgdir / "typo.yaml").write_text(base + "nz_typo: 100\n")
    (cfgdir / "dup.yaml").write_text("nz: 100\nnz: 150\n")
    (cfgdir / "sci.yaml").write_text(base)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=r"unknown config key.*nz_typo"):
        load_config("typo")
    with pytest.raises(yaml.YAMLError):
        load_config("dup")
    cfg = load_config("sci")
    assert isinstance(cfg.runtime, float)
    assert cfg.runtime == 1e22
    assert isinstance(cfg.dt_min, float)
    assert cfg.dt_min == 1e-14


def test_frozen_env_overrides_yaml(monkeypatch):
    """$VULCAN3_* select the import-frozen knobs over the YAML values."""
    monkeypatch.setenv("VULCAN3_ATOM_LIST", "H,O,C,N,S")
    monkeypatch.setenv("VULCAN3_NETWORK", "thermo/SNCHO_photo_network.txt")
    cfg = load_config("default")
    assert cfg.atom_list == ["H", "O", "C", "N", "S"]
    assert cfg.network == "thermo/SNCHO_photo_network.txt"


def test_frozen_env_replacing_a_named_value_is_logged(monkeypatch, caplog):
    """A config file that names another network than $VULCAN3_NETWORK logs both; the packaged default logs nothing."""
    monkeypatch.setenv("VULCAN3_NETWORK", "thermo/NCHO_photo_network.txt")
    monkeypatch.setenv("VULCAN3_ATOM_LIST", "H,O,C,N,S")  # what W39b.yaml names: no line for it
    with caplog.at_level("WARNING", logger="vulcan3.config"):
        load_config("default")
        assert caplog.records == []
        cfg = load_config("W39b")
    assert cfg.network == "thermo/NCHO_photo_network.txt"
    (record,) = caplog.records
    message = record.getMessage()
    assert "thermo/SNCHO_photo_network_2025.txt" in message, message
    assert "$VULCAN3_NETWORK selects 'thermo/NCHO_photo_network.txt'" in message, message
    # A named config with the template's values is still the caller's choice.
    monkeypatch.setenv("VULCAN3_NETWORK", "thermo/SNCHO_photo_network_2025.txt")
    caplog.clear()
    with caplog.at_level("WARNING", logger="vulcan3.config"):
        load_config("default")
        assert caplog.records == []
        load_config("HD189")
    assert "config 'HD189' names network 'thermo/NCHO_photo_network.txt'" in caplog.records[0].getMessage()


def test_photo_lambda_keys_clamp_the_stellar_span():
    """`photo_lambda_min` / `photo_lambda_max` bound the photolysis grid; the HD189 file spans 2-800 nm.

    The second half goes through the setup a run uses, where the grid is built from the run's own config.
    """
    from vulcan3.state import RunState, legacy_view, load_stellar_flux

    assert load_stellar_flux(load_config("default")) == (2.0, 700.0)
    assert load_stellar_flux(load_config("default", photo_lambda_min=5.0, photo_lambda_max=500.0)) == (5.0, 500.0)
    var, _, _ = legacy_view(RunState.with_pre_loop_setup(load_config("default", nz=12, photo_lambda_min=5.0)))
    assert (var.def_bin_min, float(var.bins.min())) == (5.0, 5.0)


def test_dt_max_is_capped_where_the_stage_repair_is_resolvable():
    """Derived dt_max saturates at DT_MAX_S.

    An explicit larger value is refused at OuterLoop construction (the Ros2 stage repair is unresolvable there).
    """
    from vulcan3.outer_loop import OuterLoop

    assert load_config("default").dt_max == DT_MAX_S == 1.0e15
    assert load_config("default", runtime=1e18).dt_max == 1.0e13
    with pytest.raises(ValueError, match="DT_MAX_S"):
        OuterLoop(None, None, cfg=load_config("default", dt_max=1e17))


@pytest.mark.parametrize("name", sorted(_EXPECTED_GS))
def test_adaptive_rtol_has_a_floor_in_every_shipped_config(name):
    """`use_adapt_rtol` alone must not leave rtol free to halve without bound: every shipped config carries a floor.

    The floor is at most the starting rtol, so the controller can still tighten.
    """
    cfg = load_config(name, use_adapt_rtol=True)
    assert 0.0 < cfg.rtol_min <= cfg.rtol


def test_dump_config_names_the_solver_and_still_loads(tmp_path, monkeypatch):
    """The dumped file records the process's solver and RHS form in a comment, and loads back to the same values."""
    from vulcan3 import _settings
    from vulcan3.config import dump_config

    cfg = load_config("default", nz=37)
    (tmp_path / "configs").mkdir()
    dump_config(cfg, tmp_path / "configs" / "dumped.yaml")
    first = (tmp_path / "configs" / "dumped.yaml").read_text().splitlines()[0]
    assert first == f"# written with VULCAN3_SOLVER={_settings.solver()} VULCAN3_CHEM_RHS={_settings.chem_rhs()}"
    # Once the solver module is loaded its choice is frozen: a later change of the environment is not what ran.
    from vulcan3 import jax_step

    monkeypatch.setenv("VULCAN3_SOLVER", "fast" if jax_step._SOLVER == "reference" else "reference")
    dump_config(cfg, tmp_path / "configs" / "dumped.yaml")
    assert (tmp_path / "configs" / "dumped.yaml").read_text().splitlines()[0] == first
    monkeypatch.delenv("VULCAN3_SOLVER")
    monkeypatch.chdir(tmp_path)
    again = load_config("dumped")
    assert again.nz == 37
    assert vars(again) == vars(cfg)


@pytest.mark.parametrize("name", sorted(_EXPECTED_GS))
def test_a_dumped_config_reloads_the_same_and_follows_an_edit(name, tmp_path):
    """Every shipped config survives dump and load, and an edit to `runtime` in the dump moves the derived `dt_max`."""
    from vulcan3.config import dump_config

    cfg = load_config(name)
    path = tmp_path / "dumped.yaml"
    dump_config(cfg, path)
    assert vars(load_config(path)) == vars(cfg)

    edited = yaml.safe_load(path.read_text())
    edited["runtime"] = 1.0e18
    path.write_text(yaml.safe_dump(edited))
    assert load_config(path).dt_max == 1.0e18 * _DT_MAX_RUNTIME_FRAC

    # A derived key set by hand is kept.
    by_hand = load_config(name, dt_max=1.0e9)
    dump_config(by_hand, path)
    assert load_config(path).dt_max == 1.0e9
