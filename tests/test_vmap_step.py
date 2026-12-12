"""jax.vmap(jax_ros2_step) over identical HD189 states must reproduce the single step (sol and delta) to 1e-12."""

from __future__ import annotations

import numpy as np
from _helpers import relerr


def test_vmapped_step_matches_single_step(hd189_state):
    import jax
    import jax.numpy as jnp

    import vulcan3.chem as chem_mod
    import vulcan3.jax_step as js_mod
    import vulcan3.network as net_mod
    from vulcan3.config import default_config

    y0 = jnp.asarray(np.asarray(hd189_state.var.y, dtype=np.float64))
    k_arr = jnp.asarray(np.asarray(hd189_state.var.k_arr, dtype=np.float64))
    nz, ni = y0.shape
    net_jax = chem_mod.to_jax(net_mod.parse_network(default_config().network))
    atm_static = js_mod.make_atm_static(hd189_state.atm, ni, nz)
    dt = 1e-10

    single = js_mod.jax_ros2_step(y0, k_arr, dt, atm_static, net_jax)

    # vmap over 4 replicas of y, k_arr; broadcast dt, atm_static, net_jax
    batch = 4
    vstep = jax.jit(jax.vmap(js_mod.jax_ros2_step, in_axes=(0, 0, None, None, None)))
    batched = vstep(jnp.stack([y0] * batch), jnp.stack([k_arr] * batch), dt, atm_static, net_jax)

    # The solution, and the truncation-error array the step controller reads. delta = |sol - yk2| cancels to roundoff
    # where the two stage solutions agree: with multi-threaded Eigen the batched program rounds yk2 one ulp of sol
    # away from the single step's at one HD189 cell, where delta is an exact 0, so delta's own relative error is of
    # order 1 there. The controller reads delta / sol (`_step_control._make_delta_ratio_fn`), so delta is held on the
    # scale of sol: yk2 to the same 1e-12 as sol.
    sol_ref, delta_ref = (np.asarray(a) for a in single)
    for b in range(batch):
        sol_b, delta_b = (np.asarray(a)[b] for a in batched)
        err = relerr(sol_b, sol_ref)
        assert err < 1e-12, ("sol", b, err)
        err = float(np.max(np.abs(delta_b - delta_ref) / np.maximum(np.abs(sol_ref), 1e-30)))
        assert err < 1e-12, ("delta", b, err)
