"""`runtime_validation`'s bound checks refuse their silently wrong values."""

from __future__ import annotations

import numpy as np
import pytest

_VALID = {
    "atom_list": ["H"],
    "loss_ex": [],
    "nz": 10,
    "st_factor": 0.5,
    "use_photo": False,
    "orbit_radius": 0.03,
    "r_star": 0.8,
    "edd": 0.5,
    "Kzz_prof": "file",
    "P_b": 1e9,
    "P_t": 1e-2,
    "Mp": 1.9e30,
    "Rp": 8e9,
    "rtol": 0.25,
    "geom_conv_tol": 1e-3,
    "element_budget_tol": 1e-2,
    "drift_tol": float("inf"),
    "drift_mix_floor": 1e-8,
    "slope_min_hp_frac": 0.1,
    "slope_min_cap": 1e-8,
    "slope_min_floor": 1e-10,
    "photo_lambda_min": 2.0,
    "photo_lambda_max": 700.0,
    "dt_min": 1e-14,
    "dt_max": 1e15,
    "sl_angle": 1.0,
    "humidity": 0.5,
    "count_min": 120,
    "count_max": 10000,
    "update_frq": 100,
    "conv_step": 500,
    "hybrid_central_steps": 2000,
    "hybrid_central_steps_capped": 1000,
    "batch_max_retries": 110,
    "dt_var_min": 0.5,
    "dttry": 1.0e-10,
    "ini_update_photo_frq": 100,
    "final_update_photo_frq": 5,
    "print_prog_num": 500,
    "save_evo_frq": 10,
    "live_plot_frq": 10,
    "use_adapt_rtol": True,
    "adapt_rtol_dec_period": 10,
    "adapt_rtol_inc_period": 1000,
}
_NAN = float("nan")


@pytest.mark.parametrize(
    "bad",
    [
        {"P_b": 1e-3},
        {"P_t": 0.0},
        {"Mp": _NAN},
        {"Rp": -1.0},
        {"rtol": float("inf")},
        {"geom_conv_tol": 0.0},
        {"element_budget_tol": _NAN},
        {"element_budget_tol": -float("inf")},
        {"drift_tol": 0.0},
        {"drift_tol": _NAN},
        {"drift_mix_floor": 0.0},
        {"drift_mix_floor": 1.0},
        {"slope_min_hp_frac": 0.0},
        {"slope_min_cap": 1e-11},
        # each alone fails only the finite-and-positive check, so that check is what refuses it
        {"slope_min_cap": float("inf")},
        {"slope_min_floor": -1e-10},
        # each above its 10x guard, the floor still under the cap
        {"slope_min_cap": 2e-7},
        {"slope_min_floor": 5e-9},
        {"photo_lambda_max": 1.0},
        {"photo_lambda_min": -2.0},
        {"photo_lambda_max": float("inf")},
        {"dt_min": 1e16},
        {"sl_angle": 58.0},
        {"batch_max_retries": 64},
        {"batch_max_retries": 111},
        {"dt_var_min": 0.9},
        {"dt_var_min": 1.0},
        {"dt_var_min": 0.0},
        {"dt_var_min": _NAN},
        {"dt_min": 1.0e-30},
        {"dt_min": 0.0},
        {"humidity": 50.0},
        # a one-slot look-back compares the newest state with itself
        {"conv_step": 1},
        *(
            dict(**{k: v})
            for k in (
                "count_min",
                "batch_max_retries",
                "ini_update_photo_frq",
                "final_update_photo_frq",
                "hybrid_central_steps",
                "hybrid_central_steps_capped",
                "print_prog_num",
                "save_evo_frq",
                "live_plot_frq",
                "adapt_rtol_dec_period",
                "adapt_rtol_inc_period",
            )
            # a numeric string and `true` would pass float() and fail late in int() or as a count of 1
            for v in (0, 1.5, _NAN, 2**31, "1e2", True, None)
        ),
        {"count_max": None},
        {"use_photo": True, "r_star": 0.0},
        {"use_photo": True, "r_star": _NAN},
        {"use_photo": True, "edd": None},
        {"P_b": None},
        {"Mp": None},
        {"dttry": None},
        {"dttry": 1.0e17},  # above dt_max: the first trial would skip the step cap
        {"sl_angle": None},
        {"humidity": "0.5"},
    ],
    ids=repr,
)
def test_silently_wrong_values_are_refused(bad):
    """Each value refused alone; the valid baseline passes clean."""
    from types import SimpleNamespace

    from vulcan3.runtime_validation import _validate_numerical_bounds

    assert _validate_numerical_bounds(SimpleNamespace(**_VALID)) == []
    # A counter given as a NumPy integer, as a caller's array arithmetic makes it, is a valid count.
    assert _validate_numerical_bounds(SimpleNamespace(**{**_VALID, "count_max": np.int64(10000)})) == []
    assert _validate_numerical_bounds(SimpleNamespace(**{**_VALID, "use_photo": True})) == []
    # The adaptive-rtol periods are read only when the option is on.
    off_adapt = {**_VALID, "use_adapt_rtol": False, "adapt_rtol_dec_period": 0, "adapt_rtol_inc_period": 0}
    assert _validate_numerical_bounds(SimpleNamespace(**off_adapt)) == []
    # .inf is the budget term's documented off switch.
    off = SimpleNamespace(**{**_VALID, "element_budget_tol": float("inf")})
    assert _validate_numerical_bounds(off) == []
    # A first trial below dt_min is a short first step, as in VULCAN 2.
    assert _validate_numerical_bounds(SimpleNamespace(**{**_VALID, "dttry": 1.0e-20})) == []
    assert len(_validate_numerical_bounds(SimpleNamespace(**{**_VALID, **bad}))) == 1


@pytest.mark.parametrize(
    ("flags", "expect"),
    [
        ({}, None),
        ({"use_vm_mol": True, "use_hybrid_vm_mol": True}, None),
        ({"use_moldiff": False}, None),
        ({"use_moldiff": False, "use_vm_mol": True}, "use_vm_mol=True needs use_moldiff"),
        ({"use_moldiff": False, "use_settling": True}, "use_settling=True needs use_moldiff"),
        ({"use_hybrid_vm_mol": True}, "use_hybrid_vm_mol=True needs use_vm_mol"),
        ({"use_moldiff": False, "diff_esc": ["H"]}, "diff_esc=['H'] needs use_moldiff"),
    ],
)
def test_a_diffusion_option_the_run_would_ignore_is_refused(flags, expect):
    from types import SimpleNamespace

    from vulcan3.runtime_validation import _validate_diffusion_flags

    cfg = SimpleNamespace(
        **{
            "use_moldiff": True,
            "use_vm_mol": False,
            "use_settling": False,
            "use_hybrid_vm_mol": False,
            "diff_esc": [],
            "use_topflux": False,
            **flags,
        }
    )
    errors = _validate_diffusion_flags(cfg)
    assert errors == [] if expect is None else any(expect in e for e in errors), errors


def _vul_file(tmp_path, nz):
    """Write a previous run's `.vul` pickle with `nz` layers, as the vulcan_ini modes read it."""
    import pickle

    import numpy as np

    path = tmp_path / "prev.vul"
    with path.open("wb") as fh:
        pickle.dump({"atm": {"Tco": np.full(nz, 500.0)}, "variable": {"species": ["H2"], "y": np.ones((nz, 1))}}, fh)
    return path


def _ini_tp(tmp_path, _monkeypatch):
    import numpy as np
    from _helpers import make_pco, tpk_cfg

    from vulcan3._tp_kzz import load_TPK

    pico = make_pco(1e9, 1e-2, 11)
    cfg = tpk_cfg(atm_type="vulcan_ini", vul_ini=str(_vul_file(tmp_path, 4)))
    load_TPK(cfg, np.sqrt(pico[1:] * pico[:-1]), pico=pico)


def _ini_y(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from vulcan3 import ini_abun

    monkeypatch.setattr(ini_abun, "_CFG", SimpleNamespace(vul_ini=str(_vul_file(tmp_path, 4)), use_ion=False))
    ini_abun._load_vulcan_ini_y(SimpleNamespace(pco=np.logspace(9, -2, 10)))


def _validate(**overrides):
    def call(_tmp_path, _monkeypatch):
        from vulcan3.config import load_config
        from vulcan3.runtime_validation import validate_runtime_config

        validate_runtime_config(load_config("default", **overrides))

    return call


def _conden_window(start, stop):
    def call(_tmp_path, _monkeypatch):
        from types import SimpleNamespace

        from vulcan3.runtime_validation import _validate_condensation

        cfg = SimpleNamespace(
            use_condense=True,
            condense_sp=["H2O"],
            use_moldiff=True,
            use_relax=[],
            start_conden_time=start,
            stop_conden_time=stop,
        )
        errors = _validate_condensation(cfg)
        if errors:
            raise ValueError("; ".join(errors))

    return call


def _remove_row_past_the_network(_tmp_path, _monkeypatch):
    import numpy as np

    from vulcan3 import chem_funs, rates_jax

    nr = chem_funs.NETWORK.nr
    rates_jax.apply_remove_list(chem_funs.NETWORK, np.ones((nr + 1, 3)), [nr + 1])


def _queue_without_an_array_leaf(_tmp_path, _monkeypatch):
    import functools

    from vulcan3._runner_queue import runner_queue
    from vulcan3.config import load_config
    from vulcan3.outer_loop import OuterLoop

    integ = OuterLoop.__new__(OuterLoop)  # the job-axis check runs before the runner reads its closure
    integ._cfg = load_config("default")
    integ._runner_queue = functools.partial(runner_queue, None, None)
    integ._vrunner_queue = {}
    integ.run_queue(lambda job: job, (), 1, lambda final: final)


def _queue_chunk_not_an_integer(_tmp_path, _monkeypatch):
    import functools

    import numpy as np

    from vulcan3._runner_queue import runner_queue
    from vulcan3.config import load_config
    from vulcan3.outer_loop import OuterLoop

    integ = OuterLoop.__new__(OuterLoop)  # the chunk check runs before the runner reads its closure
    integ._cfg = load_config("default")
    integ._runner_queue = functools.partial(runner_queue, None, None)
    integ._vrunner_queue = {}
    integ.run_queue(lambda job: job, (np.zeros(2),), 2, lambda final: final, chunk=2.7)


def _queue_chunk_below_one(_tmp_path, _monkeypatch):
    import numpy as np

    from vulcan3._runner_queue import runner_queue

    runner_queue(None, None, (np.zeros(2),), 2, 0, None, None)  # the chunk check runs before the closure is read


def _adjoint_n_solves_below_one(_tmp_path, _monkeypatch):
    import jax.numpy as jnp

    from vulcan3.steady_state_grad import steady_state_reaction_sensitivity

    steady_state_reaction_sensitivity(
        lambda y: y.sum(), jnp.ones((2, 2)), jnp.ones((3, 2)), None, None, compo_array=jnp.ones((2, 1)),
        dz=jnp.ones((2,)), body_dt=1e7, n_solves=0,
    )  # fmt: skip


def _gpu_kernel_on_a_jax_without_pallas_load(_tmp_path, monkeypatch):
    from jax.experimental import pallas

    from vulcan3.photo_pallas import make_two_stream_column

    monkeypatch.delattr(pallas, "load", raising=False)  # as jax 0.9.0 and later ship it
    make_two_stream_column(None)  # the API check runs before the photolysis constants are read


def _boundary_flux_row(text, n_values):
    def call(tmp_path, _monkeypatch):
        from vulcan3._transport_setup import _parse_bc_file

        path = tmp_path / "bc.txt"
        path.write_text(text)
        _parse_bc_file(str(path), n_values)

    return call


def _config_name_beside_a_folder_of_that_name(tmp_path, monkeypatch):
    from vulcan3.config import load_config

    (tmp_path / "W39b").mkdir()  # a per-case run folder
    monkeypatch.chdir(tmp_path)
    assert load_config("W39b").out_name == "W39b.vul"


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (_validate(out_name="run1"), ValueError, "out_name='run1' must be a file name, with no folder, ending in"),
        (_validate(out_name="sub/run.vul"), ValueError, "out_name='sub/run.vul' must be a file name, with no folder"),
        (_validate(ini_mix="vulcan_ini", vul_ini="no_such.vul"), ValueError, "vul_ini='no_such.vul' does not exist"),
        (_validate(atm_type="table", vul_ini="no_such.vul"), ValueError, "vul_ini='no_such.vul' does not exist"),
        (_conden_window(None, 1.0), ValueError, r"stop_conden_time=1\.0 must be a number >= start_conden_time=None"),
        (_conden_window(2.0, 1.0), ValueError, r"stop_conden_time=1\.0 must be a number >= start_conden_time=2\.0"),
        (_validate(out_name=".vul"), ValueError, "out_name='.vul'"),
        (_validate(remove_list=[0]), ValueError, r"remove_list ids \[0\] are not reactions"),
        (_validate(remove_list=None), ValueError, "remove_list"),
        (_validate(count_max=None), ValueError, r"count_max=None must be an integer"),
        (_validate(count_max=float("inf")), ValueError, r"count_max=inf must be an integer"),
        (_validate(count_max=True), ValueError, r"count_max=True must be an integer"),
        (_validate(count_max="1e4"), ValueError, r"count_max='1e4' must be an integer"),
        (_validate(st_factor=1.0), ValueError, r"st_factor=1\.0 must be a fraction in \(0, 1\)"),
        (_validate(nz=2), ValueError, r"nz=2 must be >= 3"),
        (_validate(nz=1e2), ValueError, r"nz=100\.0 must be an integer"),
        (_validate(atom_list=["O", "C"]), ValueError, r"atom_list=\['O', 'C'\] must contain H"),
        (_validate(use_photo=True, orbit_radius=0.0), ValueError, r"orbit_radius=0\.0 \(AU\) must be finite and > 0"),
        (_validate(Kzz_prof="const", const_Kzz=-1e9), ValueError, r"const_Kzz=-1000000000\.0 must be finite and >= 0"),
        (_validate(Kzz_prof="Pfunc", K_max=-1.0), ValueError, r"K_max=-1\.0 must be finite and >= 0"),
        (_validate(Kzz_prof="Pfunc", K_p_lev=-1.0), ValueError, r"K_p_lev=-1\.0 must be finite and > 0"),
        (_validate(conver_ignore="CO"), ValueError, r"conver_ignore='CO' is a bare string"),
        (_validate(use_relax="NH3"), ValueError, r"use_relax='NH3' is a bare string"),
        (_validate(diff_esc=[False]), ValueError, r"diff_esc entries \[False\] are not species names.*Quote"),
        (
            _validate(use_fix_sp_bot={False: 1e-6}),
            ValueError,
            r"use_fix_sp_bot entries \[False\] are not species names",
        ),
        (_validate(use_fix_sp_bot=["H2O"]), ValueError, r"use_fix_sp_bot=\['H2O'\] must be a mapping"),
        (_validate(ini_mix="const_mix", const_mix=["H2"]), ValueError, r"const_mix=\['H2'\] must be a mapping"),
        (_validate(ini_mix="const_mix", const_mix=None), ValueError, r"const_mix is None"),
        (_validate(atom_list=None), ValueError, r"atom_list is None"),
        (_validate(loss_ex=None), ValueError, r"loss_ex is None"),
        (_validate(loss_ex="CO"), ValueError, r"loss_ex='CO' is a bare string"),
        (_validate(atom_list="HOCN"), ValueError, r"atom_list='HOCN' is a bare string"),
        (_validate(dt_max=1e16), ValueError, r"dt_max=1e\+16 s exceeds config.DT_MAX_S"),
        (_validate(remove_list=["781"]), ValueError, r"remove_list entries \['781'\] must be integer"),
        (_validate(remove_list=[781.5]), ValueError, r"remove_list entries \[781\.5\] must be integer"),
        (_queue_chunk_below_one, ValueError, r"chunk must be an integer >= 1; got 0"),
        (_queue_chunk_not_an_integer, ValueError, r"chunk must be an integer >= 1; got 2\.7"),
        (_adjoint_n_solves_below_one, ValueError, r"n_solves=0 must be an integer >= 1"),
        (_boundary_flux_row("H 1e10\n", 2), ValueError, r"line 1 \('H 1e10'\) needs a species and 2 finite"),
        (_boundary_flux_row("H\n", 1), ValueError, r"line 1 \('H'\) needs a species and 1 finite"),
        (_boundary_flux_row("H nan\n", 1), ValueError, r"line 1 \('H nan'\)"),
        (_boundary_flux_row("# c\n  # note\nH 1\n", 1), ValueError, r"line 2 \('# note'\)"),
        (_remove_row_past_the_network, ValueError, "remove_list ids"),
        (_ini_tp, ValueError, "has 4 layers, the config's nz is 10"),
        (_ini_y, ValueError, "has 4 layers, the config's nz is 10"),
        (_queue_without_an_array_leaf, ValueError, "one leading job axis"),
        (_gpu_kernel_on_a_jax_without_pallas_load, ImportError, "needs `pallas.load`.*install jax<0.9"),
        (_config_name_beside_a_folder_of_that_name, None, None),
    ],
    ids=lambda v: getattr(v, "__name__", None),
)
def test_a_bad_setting_is_refused_where_it_is_read(call, error, match, tmp_path, monkeypatch):
    """Each refusal names the key or the file and its value, before a run spends time on it."""
    if error is None:
        call(tmp_path, monkeypatch)
        return
    with pytest.raises(error, match=match):
        call(tmp_path, monkeypatch)
