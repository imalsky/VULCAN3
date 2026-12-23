"""The certificate's cumulative column element budget.

`loss_eps` rejects a step whose unweighted atom sum JUMPS; a slow drain walks
past it.
`budget_ok` closes that: the run accumulates the per-step change of every
element's operator-weighted column, each step measured on the grid in force
during it, normalised by the fixed t=0 column (`budget_ref`), and may end only
within `element_budget_tol`. A geometry refresh moves no atom, so it never
enters the sum, and it cannot rescale a deficit already accumulated.

The carry is seeded directly: the chemistry criteria are opened up so
`conv_normal` holds on the first accepted step, leaving the budget term as the
only discriminator, and the run terminates after that one step iff the column
kept its elements.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest


def _cfg():
    """HD189 photo-off, non-hybrid, with the chemistry certificate opened up."""
    import vulcan3.legacy_io as op

    c = op.default_config()
    c.use_photo = False
    c.use_vm_mol = False
    c.use_hybrid_vm_mol = False
    c.use_print_prog = False
    c.count_min = 5
    # Isolate the budget term: any post-step longdy/longdydt passes the tight
    # branch, so `candidate` fires on the first accepted step.
    c.yconv_cri = 1.0e3
    c.slope_cri = 1.0e3
    return c


def _candidate(state, c, **extra):
    """Seed the carry past `count_min`, so the next accepted step is a certificate candidate.

    `extra` sets the fields a test varies.
    """
    t0 = 10.0 * float(c.trun_min)
    return state._replace(
        t=jnp.float64(t0),
        accept_count=jnp.int32(int(c.count_min) + 5),
        count_min_dyn=jnp.int32(int(c.count_min)),
        count_max_dyn=jnp.int32(int(c.count_min) + 10),
        runtime_dyn=jnp.float64(float(c.runtime)),
        # A lookback the step actually spans (the ring is zero-filled at t=0).
        t_time_ring=jnp.full((int(c.conv_step),), float(c.st_factor) * t0),
        aflux_change=jnp.float64(0.0),
        geom_ok=jnp.bool_(False),
        budget_ok=jnp.bool_(False),
        **extra,
    )


@pytest.mark.parametrize(
    ("drain", "scale", "reason", "why"),
    [
        (1.0, 1.0, 1, "an intact column certifies on its first candidate step"),
        (4.0, 1.0, 3, "a column that lost 75% of its carbon may not certify"),
        (1.0, 0.9, 1, "a column whose every element moved by one factor certifies"),
    ],
)
def test_certificate_requires_the_column_element_budget(drain, scale, reason, why):
    """A drained column must fall through to the step-count exit, not certify.

    `drain` scales the CH4 rows of the column the run is treated as having
    started from, and `budget_err` is seeded with the relative change from
    that column to the present one: the run behaves as if it had lost that
    much carbon since t=0 (-0.73 of the C column at 4x, against
    `element_budget_tol` 1e-2). `scale` multiplies the whole starting column:
    the term is measured relative to H, so a common factor (the
    hydrostatic renormalisation) must still certify.
    """
    import vulcan3
    import vulcan3.legacy_io as op
    from vulcan3 import op_jax, outer_loop
    from vulcan3.chem_funs import NETWORK
    from vulcan3.ini_abun import column_atoms
    from vulcan3.state import RunState

    c = _cfg()
    integ = outer_loop.OuterLoop(op_jax.Ros2JAX(), op.Output(cfg=c), cfg=c)
    state, atm_static = integ.prepare_runstate(RunState.with_pre_loop_setup(c))
    ch4 = NETWORK.species_idx["CH4"]
    started_from = column_atoms((state.y * scale).at[:, ch4].multiply(drain), state.dz, integ._compo_arr)
    now = column_atoms(state.y, state.dz, integ._compo_arr)
    seeded = _candidate(state, c, budget_err=now / started_from - 1.0)
    final = integ._runner(seeded, atm_static)
    assert int(final.termination_reason) == reason, (
        f"{why}; got reason {int(final.termination_reason)}, budget_ok "
        f"{bool(final.budget_ok)}, geom_ok {bool(final.geom_ok)}"
    )
    assert bool(final.budget_ok) is (reason == 1)
    # The geometry term is satisfied in both cases: the budget is the only
    # thing that changed the outcome.
    assert bool(final.geom_ok)
    # The exported certificate (vulcan-forward's ConvDiag reads it) gives the
    # runner's own verdict on the exit carry; the tight branch, as yconv_cri
    # is opened.
    ok, branch = vulcan3.conv_normal(final, c)
    assert (bool(ok), int(branch)) == ((True, 1) if reason == 1 else (False, 0))
    # The unconverged exit names the term that held it, and only that one.
    failing = outer_loop.certificate_failures(final, c, integ._atom_order)
    assert [t for t, _, _ in failing] == ([] if reason == 1 else ["element budget C/H"])


@pytest.mark.parametrize(("lost", "failing"), [("H", []), ("N", ["element budget N/O"])])
def test_an_open_column_is_judged_on_what_stays_closed(lost, failing):
    """With H escaping, a lost half of the H column certifies and a lost half of the N column does not."""
    import vulcan3.legacy_io as op
    from vulcan3 import op_jax, outer_loop
    from vulcan3.state import RunState

    c = _cfg()
    c.diff_esc = ["H"]
    integ = outer_loop.OuterLoop(op_jax.Ros2JAX(), op.Output(cfg=c), cfg=c)
    state, atm_static = integ.prepare_runstate(RunState.with_pre_loop_setup(c))
    budget_err = jnp.zeros_like(state.budget_err).at[integ._atom_order.index(lost)].set(-0.5)
    final = integ._runner(_candidate(state, c, budget_err=budget_err), atm_static)
    assert int(final.termination_reason) == (3 if failing else 1)
    assert [term for term, _, _ in outer_loop.certificate_failures(final, c, integ._atom_order)] == failing


def test_an_infinite_budget_tolerance_switches_the_term_off():
    """At `element_budget_tol: .inf` an open column certifies even with its H column gone (the drift is 0/0)."""
    import vulcan3
    import vulcan3.legacy_io as op
    from vulcan3 import op_jax, outer_loop
    from vulcan3.state import RunState

    c = _cfg()
    c.element_budget_tol = float("inf")
    integ = outer_loop.OuterLoop(op_jax.Ros2JAX(), op.Output(cfg=c), cfg=c)
    state, atm_static = integ.prepare_runstate(RunState.with_pre_loop_setup(c))
    lost_h = jnp.zeros_like(state.budget_err).at[integ._atom_order.index("H")].set(-1.0)
    final = integ._runner(_candidate(state, c, budget_err=lost_h), atm_static)
    assert int(final.termination_reason) == 1
    assert bool(vulcan3.conv_normal(final, c)[0])
    assert outer_loop.certificate_failures(final, c, integ._atom_order) == []


@pytest.mark.parametrize(
    ("err_c", "reason", "why"),
    [
        (0.0, 1, "a refresh alone may not manufacture a budget error"),
        (-0.012, 3, "a refresh may not dilute an accumulated deficit into tolerance"),
    ],
)
def test_a_geometry_refresh_alone_never_moves_the_budget(err_c, reason, why):
    """A refresh keeps y and changes dz, so it moves no atom and must not move the budget.

    No error appears from nothing, and an accumulated -0.012 carbon deficit is not diluted into tolerance by the
    refresh's ~3x change in the discrete column.
    """
    import numpy as np

    import vulcan3.legacy_io as op
    from vulcan3 import op_jax, outer_loop
    from vulcan3.ini_abun import column_atoms
    from vulcan3.state import RunState

    c = _cfg()
    c.geom_conv_tol = 1.0e9  # the geometry term is not under test here
    integ = outer_loop.OuterLoop(op_jax.Ros2JAX(), op.Output(cfg=c), cfg=c)
    state, atm_static = integ.prepare_runstate(RunState.with_pre_loop_setup(c))
    nz = state.y.shape[0]
    h = integ._atom_order.index("H")
    ci = integ._atom_order.index("C")
    dz_seed = state.dz / jnp.linspace(3.0, 1.0, nz)
    budget_err = jnp.zeros((integ._compo_arr.shape[1],)).at[ci].set(err_c)
    col_seed = column_atoms(state.y, dz_seed, integ._compo_arr)
    budget_ref = col_seed.at[ci].divide(1.0 + err_c)
    seeded = _candidate(state, c, dz=dz_seed, budget_ref=budget_ref, budget_err=budget_err)
    final = integ._runner(seeded, atm_static)
    assert int(final.termination_reason) == reason, (
        why,
        int(final.termination_reason),
        np.asarray(final.budget_drift),
    )
    assert bool(final.budget_ok) is (reason == 1), (
        why,
        int(final.termination_reason),
        np.asarray(final.budget_drift),
    )
    # The deficit survives the refresh undiluted.
    assert float(final.budget_drift[ci]) == pytest.approx(err_c, rel=0.05, abs=1e-4), float(final.budget_drift[ci])
    # The reference is fixed, and the stored drift is its accumulator read
    # relative to H.
    assert np.array_equal(np.asarray(final.budget_ref), np.asarray(budget_ref))
    err = np.asarray(final.budget_err)
    rel = (1.0 + err) / (1.0 + err[h]) - 1.0
    assert np.allclose(rel, np.asarray(final.budget_drift), rtol=0, atol=1e-12)


def test_a_column_that_only_trades_water_keeps_its_budget():
    """With condensing water the budget reads C, N and the hydrogen outside water: lost water passes, lost H2 shows."""
    import numpy as np

    from vulcan3 import make_config
    from vulcan3.chem_funs import spec_list
    from vulcan3.composition import budget_columns

    cfg = make_config(use_condense=True, condense_sp=["H2O"])
    weights, closed = budget_columns(cfg)
    assert [cfg.atom_list[i] for i in closed] == ["H", "C", "N"]
    per_species = dict(zip(spec_list, weights[:, list(closed)].tolist(), strict=True))
    want = {"H2O": [0, 0, 0], "H2": [2, 0, 0], "CO": [-2, 1, 0], "NH3": [3, 0, 1]}
    np.testing.assert_allclose([per_species[sp] for sp in want], list(want.values()))
