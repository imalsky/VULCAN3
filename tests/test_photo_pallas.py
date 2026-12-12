"""The Pallas photolysis column (`photo_pallas`) must agree with the XLA pair it replaces under `ffi` on a CUDA device.

The photolysis branch is built both ways from one state. On HD 189733 b's converged column
(`tests/data/adj_state_hd189.npz`, after one XLA call so `dflux_u` and `aflux` are real) and on lane copies of it with
every species scaled by 0.7-1.3, solo and under vmap, the two give the same depth, fluxes, photolysis rates and
`aflux_change` to roundoff, and the same tangents: solo, vmapped over directions as `run_jvp` takes them, and vmapped
over lanes. The gated form, which writes in place on the lanes that take, agrees with the XLA path's `where` and
leaves the other lanes' fields bitwise. A small isothermal case adds T-dependent cross sections. A batched run on the
kernel freezes a lane gone non-finite on a photolysis tick at its pre-step carry but for the photolysis fields, which
are that tick's. Run with JAX_PLATFORMS=cuda, and VULCAN3_RUN_SLOW=1 for that batched run (full tier); elsewhere the
tests skip.
"""

from __future__ import annotations

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _helpers import ROOT

pytestmark = [pytest.mark.gpu, pytest.mark.strict_isolation]

# Field -> the axis a column runs along: a bin's column for the fluxes, a reaction's row of layers for k_arr; None:
# elementwise.
FIELDS = {"tau": -2, "sflux": -2, "aflux": -2, "dflux_u": -2, "k_arr": -1, "aflux_change": None}
# Kernel against XLA pair: max |difference| along a column divided by the column's largest |value|; every cell of both
# forms must be finite. The kernel sums the depth and runs both sweeps in layer order, the pair as a cumsum and
# associative scans. Largest measured over both cases, solo, vmap and jvp (RTX 6000 Ada): tau 4.4e-16, sflux 3.0e-16,
# aflux 2.8e-12, dflux_u 1.0e-8, k_arr 3.5e-13, aflux_change 1.5e-14; tangents equal but for aflux_change.
BARS = {"tau": 1e-14, "sflux": 1e-14, "aflux": 1e-10, "dflux_u": 1e-6, "k_arr": 1e-11, "aflux_change": 1e-12}
N_LANES = 4
LANE_SCALE = (0.7, 1.3)
TANGENT_SCALE = 1e-3  # relative size of the random input tangents


def _require_cuda() -> None:
    if jax.default_backend() not in ("gpu", "cuda"):
        pytest.skip(
            f"the Pallas photolysis kernel runs on a CUDA device and JAX's default backend here is "
            f"{jax.default_backend()!r}: run with JAX_PLATFORMS=cuda"
        )


def _column_err(got, ref, axis: int | None) -> float:
    """Return the error along `axis` (None: elementwise); inf if either form has a non-finite cell."""
    got, ref = np.asarray(got), np.asarray(ref)
    if not (np.all(np.isfinite(got)) and np.all(np.isfinite(ref))):
        return np.inf
    if axis is None:
        return float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-300)))
    peak = np.max(np.abs(ref), axis=axis)
    return float(np.max(np.max(np.abs(got - ref), axis=axis) / np.where(peak > 0, peak, 1.0)))


def _assert_agree(got, ref, what: str) -> None:
    errs = {f: _column_err(getattr(got, f), getattr(ref, f), axis) for f, axis in FIELDS.items()}
    print(what, {f: f"{e:.2e}" for f, e in errs.items()})
    bad = {f: e for f, e in errs.items() if not e <= BARS[f]}
    assert not bad, f"{what}: kernel against XLA pair over the bar (inf: a non-finite cell): {bad}"


def _branches(photo_static, monkeypatch) -> dict:
    from vulcan3 import _loop_branches

    forms = {}
    for name, on in (("xla", False), ("kernel", True)):
        monkeypatch.setattr(_loop_branches, "_takes_gpu_column", lambda on=on: on)
        forms[name] = _loop_branches._make_photo_branch(photo_static)
    return forms


def _gated(forms: dict) -> dict:
    """Return the gated forms `fn(state, take)`: the kernel's in place, the XLA path's `where` (`_photo_update`)."""
    from vulcan3._carry import _PHOTO_FIELDS

    def xla(s, take):
        p = forms["xla"](s)
        return s._replace(**{f: jnp.where(take, getattr(p, f), getattr(s, f)) for f in _PHOTO_FIELDS})

    return {"kernel": forms["kernel"], "xla": xla}


def _setup(cfg):
    """`(photo_static, state)`: the runner's photolysis constants and the packed pre-loop carry of `cfg`."""
    import vulcan3.legacy_io as op
    from vulcan3 import op_jax, outer_loop
    from vulcan3.state import RunState, legacy_view, runstate_from_store

    rs = RunState.with_pre_loop_setup(cfg)
    var, atm, para = legacy_view(rs)
    var_entry = copy.deepcopy(var)
    integ = outer_loop.OuterLoop(op_jax.Ros2JAX(rs.photo_static), op.Output())
    integ.ensure_runner(var_entry, atm)
    rs_entry = runstate_from_store(var_entry, atm, para, cfg)._replace(photo_static=rs.photo_static)
    return integ.photo_static, integ.pack_state(rs_entry)


def _with_y(s, y, dz=None):
    return s._replace(y=y, ymix=y / jnp.sum(y, axis=-1, keepdims=True), dz=s.dz if dz is None else dz)


def _inputs(s) -> tuple:
    """Return the branch's differentiable inputs: y (with ymix), dz, the T-dependent cross sections, dflux_u."""
    return s.y, s.dz, s.pv.p_absp_T_cross, s.dflux_u


def _with_inputs(s, y, dz, absp_T_cross, dflux_u):
    s = _with_y(s, y, dz)
    return s._replace(dflux_u=dflux_u, pv=s.pv._replace(p_absp_T_cross=absp_T_cross))


def _directions(primals, key, n: int) -> list[tuple]:
    keys = jax.random.split(key, n * len(primals))
    return [
        tuple(TANGENT_SCALE * p * jax.random.normal(keys[i * len(primals) + j], p.shape) for j, p in enumerate(primals))
        for i in range(n)
    ]


def _check(photo_static, s, monkeypatch) -> None:
    forms = _branches(photo_static, monkeypatch)
    s = jax.jit(forms["xla"])(s)  # a real dflux_u and aflux to start from
    solo = {k: jax.jit(f)(s) for k, f in forms.items()}
    _assert_agree(solo["kernel"], solo["xla"], "solo")

    scale = jax.random.uniform(
        jax.random.PRNGKey(0), (N_LANES, 1, s.y.shape[1]), minval=LANE_SCALE[0], maxval=LANE_SCALE[1]
    )
    lanes = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (N_LANES, *jnp.shape(x))), s)
    lanes = _with_y(lanes, lanes.y * scale)
    batched = {k: jax.jit(jax.vmap(fn))(lanes) for k, fn in forms.items()}
    _assert_agree(batched["kernel"], batched["xla"], "vmap over lanes")
    take = jnp.arange(N_LANES) % 2 == 0  # the lanes that do not take keep their fields, bitwise
    gated = _gated(forms)
    in_place = {k: jax.jit(jax.vmap(fn))(lanes, take) for k, fn in gated.items()}
    _assert_agree(in_place["kernel"], in_place["xla"], "gated, vmap over lanes")
    kept = np.logical_not(np.asarray(take))
    for f in FIELDS:
        got, old = np.asarray(getattr(in_place["kernel"], f)), np.asarray(getattr(lanes, f))
        assert np.array_equal(got[kept], old[kept]), f"gated: a lane that does not take changed its {f}"

    primals = _inputs(s)
    directions = _directions(primals, jax.random.PRNGKey(1), 2)
    stacked = tuple(jnp.stack(t) for t in zip(*directions, strict=True))
    lane_dirs = tuple(jnp.stack(t) for t in zip(*_directions(primals, jax.random.PRNGKey(2), N_LANES), strict=True))
    out = {}
    for name, fn in forms.items():

        def tangent(state, t, fn=fn):
            return jax.jvp(lambda *p: fn(_with_inputs(state, *p)), _inputs(state), t)[1]

        out[name] = (
            jax.jit(tangent)(s, directions[0]),
            jax.jit(jax.vmap(tangent, in_axes=(None, 0)))(s, stacked),
            jax.jit(jax.vmap(tangent))(lanes, lane_dirs),
        )
    for name, fn in gated.items():

        def gated_tangent(state, t, take, fn=fn):
            return jax.jvp(lambda *p: fn(_with_inputs(state, *p), take), _inputs(state), t)[1]

        out[name] += (jax.jit(jax.vmap(gated_tangent))(lanes, lane_dirs, take),)
    for i, what in enumerate(("jvp", "jvp, two directions", "jvp, vmap over lanes", "gated jvp, vmap over lanes")):
        _assert_agree(out["kernel"][i], out["xla"][i], what)


def test_kernel_matches_xla_on_the_hd189_converged_column(monkeypatch):
    _require_cuda()
    from vulcan3.config import default_config

    photo_static, s = _setup(default_config())
    d = np.load(ROOT / "tests" / "data" / "adj_state_hd189.npz")
    assert d["y_star"].shape == s.y.shape, "the HD189 fixture does not match the default config's column"
    # The loop's clip zeroes finite negatives; the fixture keeps a few (down to -444 cm^-3), where the XLA pair's own
    # tangent is non-finite in its 30-166 nm bins.
    y = jnp.maximum(jnp.asarray(d["y_star"]), 0.0)
    _check(photo_static, _with_y(s, y, dz=jnp.asarray(d["dz"])), monkeypatch)


def test_kernel_matches_xla_with_t_dependent_cross_sections(monkeypatch):
    _require_cuda()
    from vulcan3.config import default_config

    cfg = default_config()
    cfg.nz = 30
    cfg.ini_mix = "const_mix"
    cfg.atm_type = "isothermal"
    cfg.Kzz_prof = "Pfunc"
    cfg.T_cross_sp = ["H2O"]
    cfg.const_mix = {**cfg.const_mix, "H2O": 1e-3}
    photo_static, s = _setup(cfg)
    assert photo_static.photo_data.absp_T_cross.shape[0] > 0
    _check(photo_static, s, monkeypatch)


@pytest.mark.slow
def test_kernel_lane_gone_nonfinite_keeps_this_ticks_photolysis(monkeypatch):
    """`test_vmap_photo_batch`'s non-finite lane, on a runner built with the kernel's photolysis column.

    The kernel writes a lane's photolysis fields in place, so the freeze passes them through: the lane keeps this
    tick's, computed from its last good state, and the rest of its pre-step carry, `aflux_change` included. Keeping
    the pre-step fields too would hold a second copy of them live on every photolysis tick (notes "Decided by the
    maintainer, not to be re-opened").
    """
    _require_cuda()
    from test_vmap_photo_batch import check_lane_gone_nonfinite_keeps_its_whole_carry

    from vulcan3 import _loop_branches

    built = []

    def takes_kernel() -> bool:
        built.append(True)
        return True

    monkeypatch.setattr(_loop_branches, "_takes_gpu_column", takes_kernel)
    check_lane_gone_nonfinite_keeps_its_whole_carry(in_place=True)
    assert built, "the runner did not build its photolysis branch, so the kernel was not tested"
