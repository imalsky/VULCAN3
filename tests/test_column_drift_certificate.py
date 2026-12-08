"""The certificate's column-drift term (`drift_tol`, off by default).

A column can pass the long-dy test while a gas column still moves: the look-back is at most `conv_step` states long,
so a slow trend reads as converged. The drift term projects each counted gas column's change since the look-back
state over the time already run, and the run may end only if that stays below `drift_tol`.

The carry is seeded as in `test_element_budget_certificate`: the chemistry criteria are opened up, so the first
accepted step is a certificate candidate. The ring holds today's column in every slot but those at the look-back.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

_TOL = 0.3


@pytest.mark.parametrize(
    ("lookback_ch4", "drift_tol", "reason", "why"),
    [
        (1.0, _TOL, 1, "a column that has not moved certifies"),
        (0.8, _TOL, 3, "CH4 that grew by 0.2 of today's column over the last half of the run may not certify"),
        (0.8, float("inf"), 1, "with the term off the same column certifies"),
    ],
)
def test_certificate_requires_a_still_column(lookback_ch4, drift_tol, reason, why):
    """The look-back slots' CH4 column is `lookback_ch4` times today's; every other slot holds today's column.

    They sit at half the elapsed time, so at 0.8 the projected change over the time already run is
    0.2 * t / (t / 2) = 0.4: above `_TOL`, where the change alone (0.2) is below it, and only those slots differ.
    """
    import vulcan3
    import vulcan3.legacy_io as op
    from vulcan3 import op_jax, outer_loop
    from vulcan3.chem_funs import NETWORK
    from vulcan3.state import RunState

    c = op.default_config()
    c.use_photo = False
    c.use_vm_mol = False
    c.use_hybrid_vm_mol = False
    c.use_print_prog = False
    c.count_min = 5
    c.yconv_cri = 1.0e3
    c.slope_cri = 1.0e3
    c.drift_tol = drift_tol
    integ = outer_loop.OuterLoop(op_jax.Ros2JAX(), op.Output(cfg=c), cfg=c)
    state, atm_static = integ.prepare_runstate(RunState.with_pre_loop_setup(c))
    ch4 = NETWORK.species_idx["CH4"]
    t0 = 10.0 * float(c.trun_min)
    n_slots = int(c.conv_step)
    times = np.linspace(0.1 * t0, 0.9 * t0, n_slots)
    # The slots within 2% of t0 of the look-back target, so the slot the step picks is among them.
    lookback = np.abs(times - float(c.st_factor) * t0) < 0.02 * t0
    ring = np.broadcast_to(np.asarray(state.y), state.y_time_ring.shape).copy()
    ring[lookback, :, ch4] *= lookback_ch4
    seeded = state._replace(
        t=jnp.float64(t0),
        # A step far shorter than t0 keeps the look-back target at half of t0.
        dt=jnp.float64(1.0e-3 * t0),
        accept_count=jnp.int32(int(c.count_min) + 5),
        count_min_dyn=jnp.int32(int(c.count_min)),
        count_max_dyn=jnp.int32(int(c.count_min) + 10),
        runtime_dyn=jnp.float64(float(c.runtime)),
        t_time_ring=jnp.asarray(times),
        y_time_ring=jnp.asarray(ring),
        aflux_change=jnp.float64(0.0),
        geom_ok=jnp.bool_(False),
        budget_ok=jnp.bool_(False),
    )
    final = integ._runner(seeded, atm_static)
    assert int(final.termination_reason) == reason, (
        f"{why}; got reason {int(final.termination_reason)}, drift_proj {float(final.drift_proj):.3g}"
    )
    ok, _ = vulcan3.conv_normal(final, c)
    assert bool(ok) is (reason == 1)
    failing = outer_loop.certificate_failures(final, c, integ._atom_order)
    assert [t for t, _, _ in failing] == ([] if reason == 1 else ["column drift CH4"]), failing
    if drift_tol == float("inf"):
        assert float(final.drift_proj) == 0.0  # off: the term is not computed
    elif reason == 3:
        assert float(final.drift_proj) == pytest.approx(0.4, rel=0.05)
