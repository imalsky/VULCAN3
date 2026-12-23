"""A fixed surface value is held inside the Ros2 step, not only reset after it (notes "Parity ledger", C39).

Known answer: with no chemistry and no molecular diffusion, a trace gas held at the surface and absent aloft fills the
column to the surface mixing ratio. One step far longer than the mixing time must land there. With the surface cell
left free, as VULCAN 2 does, the same step spreads the one cell's gas over the column.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
from _helpers import fast_cfg

from vulcan3 import RunState, chem_funs, legacy_io, op_jax
from vulcan3._adjoint_core import _make_body_map
from vulcan3._loop_body import _ros2_solve
from vulcan3.outer_loop import OuterLoop
from vulcan3.steady_state_grad import make_body_terms

_MIX = 1.0e-6
_STEP_S = 1.0e6  # long enough that a cell left free in the map shows
_MIXING_TIMES = 1.0e6  # step length; for this linear column the step's error is about its inverse


def _runner_inputs(**overrides):
    cfg = fast_cfg(nz=12, use_moldiff=False, use_vm_mol=False, use_hybrid_vm_mol=False, use_condense=False, **overrides)
    cfg.element_budget_tol = float("inf")  # a surface pin opens the column
    integ = OuterLoop(op_jax.Ros2JAX(), legacy_io.Output(), cfg=cfg)
    state, atm_static = integ.prepare_runstate(RunState.with_pre_loop_setup(cfg))
    return integ, state, atm_static


def _solve(integ, state, atm_static):
    env = SimpleNamespace(net=chem_funs.NET_JAX, statics=integ._statics)
    return _ros2_solve(env, state, atm_static, matrix_free=True)


def test_one_long_step_fills_the_column_from_the_surface():
    i = chem_funs.spec_list.index("HCN")
    integ, state, atm_static = _runner_inputs(use_fix_sp_bot={"HCN": _MIX})
    layer = jnp.sum(state.y, axis=1)
    y = state.y.at[:, i].set(0.0).at[0, i].set(_MIX * layer[0])
    height = float(jnp.sum(atm_static.dzi))
    dt = _MIXING_TIMES * height**2 / float(jnp.min(atm_static.Kzz))
    state = state._replace(y=y, k_arr=jnp.zeros_like(state.k_arr), dt=jnp.float64(dt))

    sol, delta = _solve(integ, state, atm_static)

    np.testing.assert_allclose(np.asarray(sol[:, i] / layer), _MIX, rtol=1e-3)
    assert float(delta[0, i]) == 0.0


def test_the_hycean_pin_holds_its_two_cells_once_it_trips():
    pins = np.array([chem_funs.spec_list.index(sp) for sp in ("H2", "He")])
    integ, state, atm_static = _runner_inputs(use_fix_H2He=True)
    trip = float(integ._statics.hycean_pin_time)
    for t, held in ((0.5 * trip, False), (1.5 * trip, True)):
        s = state._replace(t=jnp.float64(t), dt=jnp.float64(1.0))
        sol, _ = _solve(integ, s, atm_static)
        moved = np.asarray(sol)[0] != np.asarray(state.y)[0]
        assert not moved[pins].any() if held else moved[pins].all()
        assert moved[chem_funs.spec_list.index("H2O")]  # only the pinned cells of the layer are held


def test_the_adjoint_map_is_one_runner_step():
    """The reverse-mode map pins the same cells at the same point of the step, on a value the rebalance rescales."""
    integ, state, atm_static = _runner_inputs(
        use_fix_sp_bot={"NH3": 1.0e-2}, count_max=1, rtol=1.0e30, loss_eps=1.0e30, dt_min=1.0e-15
    )
    # The cap ends a run on the first count above it, so a run entered at the cap takes one step.
    state = state._replace(dt=jnp.float64(_STEP_S), accept_count=jnp.int32(1))
    final = integ._runner(state, atm_static)
    assert int(final.accept_count) == 2

    atm_step, terms = make_body_terms(integ, state, atm_static)
    _, body_map, _, _ = _make_body_map(state.y, state.k_arr, atm_step, chem_funs.NET_JAX, _STEP_S, None, terms)
    kept = np.asarray(final.y) > 0.0  # the map leaves out the runner's clip
    np.testing.assert_allclose(np.asarray(body_map(state.y))[kept], np.asarray(final.y)[kept], rtol=1e-9)
