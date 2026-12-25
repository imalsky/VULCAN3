"""Tests for the production reverse-mode steady-state reaction sensitivity.

Three layers:
* Fast unit tests of the algebra (zero mask, null-space
  deflation); no converged column needed.
* The photolysis recompute against the runner's own photo branch on a
  column with condensates, in a child process (its network is import-frozen).
* A slow HD189 fixture regression running the full adjoint against the
  documented finite-difference anchors; pays a ~10-20 min cold compile, so
  it is skipped unless `VULCAN3_RUN_SLOW=1`.

The fast tests cannot cover end-to-end correctness: `jax_ros2_step` uses
import-baked atom-projection tables sized for the active network.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from vulcan3._adjoint_core import _BODY_MAP_DT_MAX, _conserved_null_basis, _safe_inv_y
from vulcan3.steady_state_grad import steady_state_reaction_sensitivity

DATA = Path(__file__).resolve().parent / "data"
HD189_FIXTURE = DATA / "adj_state_hd189.npz"
PROJ_TOL = 1e-12  # the projector removes spanned directions to roundoff
BASIS_TOL = 1e-10  # orthonormality and span of the QR null basis

# Centered-FD truth for the HD189 photo-off CH4 loss, from the validated
# jax_paper/scripts/adj_solvermap_gmres.py run. 13/14 are a forward/reverse
# rate pair.
HD189_FD_ANCHORS = {13: -5.651e-01, 14: +5.651e-01}


# Fast unit tests (no converged column, no Krylov)


def test_safe_inv_y_masks_exact_zeros():
    """1/y* maps exact zeros to 0, not inf (the closed-column NaN guard)."""
    y = jnp.array([[1.0, 0.0, 4.0], [0.0, 2.0, 0.0]])
    inv = _safe_inv_y(y)
    assert bool(jnp.all(jnp.isfinite(inv)))
    # nonzero entries are reciprocated, zeros stay zero
    assert np.allclose(np.asarray(inv), np.array([[1.0, 0.0, 0.25], [0.0, 0.5, 0.0]]))


def test_conserved_null_basis_annihilates_atom_vectors():
    """The deflation projector kills the analytic atom-count vectors.

    A wrong `dz`, a mis-sliced `compo` or a wrong log-space scaling breaks it.
    """
    rng = np.random.default_rng(0)
    nz, ni, n_atoms = 6, 4, 3
    y_star = jnp.asarray(rng.uniform(1.0, 10.0, size=(nz, ni)))
    compo = jnp.asarray(rng.integers(0, 3, size=(ni, n_atoms)).astype(float))
    dz = jnp.asarray(rng.uniform(0.5, 2.0, size=nz))

    Q = _conserved_null_basis(y_star, compo, dz)

    # Q is orthonormal and spans exactly the populated atom columns.
    n_pop = int((np.asarray(compo).sum(axis=0) > 0).sum())
    assert Q.shape == (nz * ni, n_pop)
    assert float(jnp.linalg.norm(Q.T @ Q - jnp.eye(Q.shape[1]))) < BASIS_TOL

    # proj annihilates every log-space atom-count vector c_e.
    Q_np = np.asarray(Q)
    compo_np = np.asarray(compo)
    for e in np.where(compo_np.sum(axis=0) > 0)[0]:
        c_e = (np.asarray(y_star) * (compo_np[:, e][None, :] * np.asarray(dz)[:, None])).ravel()
        proj_c = c_e - Q_np @ (Q_np.T @ c_e)
        assert np.linalg.norm(proj_c) / np.linalg.norm(c_e) < PROJ_TOL


def _no_atoms():
    """Return an all-zero compo."""
    return jnp.ones((3, 2)), jnp.zeros((2, 4)), jnp.ones((3,))


def _rank_deficient():
    """Two identical atom columns: the c_e stack is rank 1."""
    rng = np.random.default_rng(3)
    nz, ni = 4, 3
    y_star = jnp.asarray(rng.uniform(1.0, 5.0, size=(nz, ni)))
    dz = jnp.asarray(rng.uniform(0.5, 2.0, size=nz))
    col = np.array([1.0, 2.0, 0.0])
    return y_star, jnp.asarray(np.stack([col, col], axis=1)), dz


def _zero_column():
    """Atom 1 lives only in species 1, whose y* is 0 everywhere."""
    y_star = jnp.asarray(np.array([[1.0, 0.0], [2.0, 0.0], [1.0, 0.0]]))
    compo = jnp.asarray(np.array([[1.0, 0.0], [0.0, 1.0]]))
    return y_star, compo, jnp.ones((3,))


@pytest.mark.parametrize(
    ("inputs", "match"),
    [
        (_no_atoms, "no populated atom columns"),
        (_rank_deficient, "rank-deficient"),
        (_zero_column, "all-zero"),
    ],
    ids=["no_atoms", "rank_deficient", "zero_column"],
)
def test_conserved_null_basis_refuses_degenerate_columns(inputs, match):
    """Degenerate atom columns raise instead of deflating an arbitrary (non-null) direction from the unpivoted QR."""
    with pytest.raises(ValueError, match=match):
        _conserved_null_basis(*inputs())


def test_non_finite_diagnostics_refuse_instead_of_passing():
    """A NaN reads False in every comparison: the solve, the audit and the rebuild check must not call that success."""
    from vulcan3 import _adjoint_audit
    from vulcan3._adjoint_core import _lgmres_solve
    from vulcan3.config import default_config
    from vulcan3.steady_state_grad import _worst_rel

    with pytest.raises(RuntimeError, match="no finite residual"):
        _lgmres_solve(lambda x: np.full_like(x, np.nan), np.ones(2))

    assert _worst_rel(np.array([np.nan, 1.0]), np.array([1.0, 1.0])) == np.inf
    assert _worst_rel(np.array([1.0]), np.array([1.0])) == 0.0

    def nan_probe(*_args):
        return None, lambda y: y * jnp.nan, None, None

    y = jnp.ones((3, 2))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_adjoint_audit, "_make_body_map", nan_probe)
        report = _adjoint_audit.audit_adjoint_scope(
            y, None, None, None, cfg=default_config(), body_dt=1e7, print_report=False
        )
    assert not report["ok"]
    assert "probe_non_finite" in {f["code"] for f in report["findings"]}


def test_audit_scan_reads_the_gas_mixing_ratio():
    """With a condensate, the audit's scan floor uses the runner's gas-only mixing ratio.

    A gas at 1e-10 cm^-3 under a 1e10 cm^-3 cloud is 1e-20 of the total but all of the gas column, so its defect counts.
    """
    from vulcan3 import _adjoint_audit
    from vulcan3.config import default_config
    from vulcan3.steady_state_grad import BodyTerms

    def doubled_gas(*_args):
        return None, lambda y: y.at[:, 0].multiply(2.0), None, None

    y = jnp.asarray([[1e-10, 1e10]] * 3)
    terms = BodyTerms(gas_mask=jnp.asarray([True, False]))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_adjoint_audit, "_make_body_map", doubled_gas)
        report = _adjoint_audit.audit_adjoint_scope(
            y, None, None, None, cfg=default_config(), body_terms=terms, body_dt=1e7, print_report=False
        )
    assert report["max_rel_defect"] == pytest.approx(1.0)


def test_poor_convergence_warns():
    """A poor residual or a loose fixed point warns though the caller never inspects `info`; a good solve is silent."""
    import warnings as _w

    from vulcan3.steady_state_grad import _warn_poor_convergence

    with pytest.warns(UserWarning, match="stagnation"):
        _warn_poor_convergence(0.5, 0.0)
    with pytest.warns(UserWarning, match="fixed point"):
        _warn_poor_convergence(0.0, 0.1)
    with pytest.warns(UserWarning, match="ensemble spread"):
        _warn_poor_convergence(0.0, 0.0, 0.3)
    with _w.catch_warnings():
        _w.simplefilter("error")  # a well-converged solve must not warn
        _warn_poor_convergence(1e-3, 1e-4, 0.05)


def test_body_dt_danger_zone_rejected():
    """A body_dt in the near-singular danger zone is refused up front."""
    dummy = jnp.ones((2, 2))
    with pytest.raises(ValueError, match="danger zone"):
        steady_state_reaction_sensitivity(
            lambda y: y.sum(),
            dummy,
            jnp.ones((3, 2)),
            None,
            None,
            compo_array=jnp.ones((2, 1)),
            dz=jnp.ones((2,)),
            body_dt=10 * _BODY_MAP_DT_MAX,
        )


def test_missing_body_dt_is_refused_with_the_fix():
    """Each entry point refuses a call without body_dt and names the run's final time step."""
    from vulcan3.config import default_config
    from vulcan3.steady_state_grad import audit_adjoint_scope, steady_state_input_sensitivity

    y, k, compo, dz = jnp.ones((2, 2)), jnp.ones((3, 2)), jnp.ones((2, 1)), jnp.ones((2,))

    def loss(y):
        return y.sum()

    with pytest.raises(ValueError, match=r"body_dt=float\(final\.dt\)"):
        steady_state_reaction_sensitivity(loss, y, k, None, None, compo_array=compo, dz=dz)
    with pytest.raises(ValueError, match=r"body_dt=float\(final\.dt\)"):
        steady_state_input_sensitivity(loss, y, k, None, None, 0.0, lambda _p: (None, None), compo_array=compo, dz=dz)
    with pytest.raises(ValueError, match=r"body_dt=float\(final\.dt\)"):
        audit_adjoint_scope(y, k, None, None, cfg=default_config(), print_report=False)


_PHOTO_UNDER_A_CLOUD = r"""
import jax.numpy as jnp, numpy as np
import vulcan3
from vulcan3 import chem_funs, legacy_io, op_jax, outer_loop
from vulcan3.phy_const import G_grav
from vulcan3.steady_state_grad import make_photo_recompute_k

Rp = 7.1492e9
cfg = vulcan3.load_config(
    "default", atm_type="isothermal", Tiso=200.0, atm_base="H2", use_vm_mol=False, use_hybrid_vm_mol=False, nz=60,
    P_b=5e9, P_t=1e-2, Rp=Rp, Mp=2479.0 * Rp**2 / G_grav, use_Kzz=True, Kzz_prof="const", const_Kzz=1e8,
    use_vz=False, use_moldiff=True, use_photo=True, use_ion=False, ini_mix="const_mix",
    const_mix={"H2": 0.864, "He": 0.134, "CH4": 1.8e-3, "NH3": 7e-4, "H2O": 1.0e-3},
    use_topflux=False, use_botflux=False, use_fix_sp_bot={}, use_ini_cold_trap=False, use_print_prog=False,
    use_condense=True, use_settling=True, condense_sp=["H2O", "NH3"], non_gas_sp=["H2O_l_s", "NH3_l_s"],
    r_p={"H2O_l_s": 5e-5, "NH3_l_s": 5e-5}, rho_p={"H2O_l_s": 0.9, "NH3_l_s": 0.7}, use_relax=[], humidity=1.0,
    fix_species=[], element_budget_tol=float("inf"),  # condensation opens the column
    network="thermo/NCHO_photo_network_lowT_Jupiter.txt",
)
rs = vulcan3.RunState.with_pre_loop_setup(cfg)
integ = outer_loop.OuterLoop(op_jax.Ros2JAX(), legacy_io.Output(cfg=cfg), cfg=cfg)
state, _ = integ.prepare_runstate(rs)
env = integ._make_runner_jvp.args[0]  # the runner's own closure inputs
y = np.asarray(state.y).copy()
y[y < cfg.pos_cut] = 0.0  # the clip is then the identity, so only the mixing-ratio denominator can differ
gas_col = y[:, np.asarray(env.gas_indx_mask)].sum(axis=1)
for sp in cfg.non_gas_sp:
    y[:, chem_funs.spec_list.index(sp)] = 0.2 * gas_col
y = jnp.asarray(y)
k_runner = np.asarray(env.photo_branch(state._replace(y=y, ymix=env.clip_fn(y)[1])).k_arr)
k_adjoint = np.asarray(make_photo_recompute_k(integ.photo_static, state)(y))
assert np.array_equal(k_adjoint, k_runner), int((k_adjoint != k_runner).sum())
"""


def test_photo_recompute_is_the_runner_photolysis_under_a_cloud():
    """`make_photo_recompute_k` rebuilds the runner's photolysis rows bit for bit on a column with condensates.

    The runner's mixing ratio sums the gas species only. The single-scattering albedo is a ratio within a layer, so a
    total-species denominator changed J at roundoff only, but the docstring promises the runner's arithmetic. The
    check feeds the branch the clip's mixing ratio of a synthetic cloud, not the ymix a converged run carries.
    """
    from _helpers import run_child

    run_child(_PHOTO_UNDER_A_CLOUD, network="thermo/NCHO_photo_network_lowT_Jupiter.txt", label="photo recompute")


# Slow end-to-end regression on a real HD189 column


@pytest.mark.slow
@pytest.mark.skipif(not HD189_FIXTURE.exists(), reason="HD189 adjoint fixture missing")
def test_hd189_reaction_sensitivity_regression():
    """Reproduce the HD189 CH4 finite-difference anchors at percent level.

    Full solver-map adjoint (body_dt=1e7, n_solves=3) on the saved
    converged photo-off state. Sign and top-6 ranking are the strongest
    assertions.
    """
    from vulcan3 import chem_funs
    from vulcan3.jax_step import AtmStatic

    d = np.load(HD189_FIXTURE, allow_pickle=True)
    nz = int(d["nz"])
    y_star = jnp.asarray(d["y_star"])
    k_arr = jnp.asarray(d["k_arr"])
    dz = jnp.asarray(d["dz"])
    compo = jnp.asarray(d["compo"])
    _atm_fields = {k[5:]: jnp.asarray(d[k]) for k in d.files if k.startswith("atm__")}
    # HD189 ships diff_esc: []; splice an all-False diff_esc_mask into fixtures that lack it.
    _atm_fields.setdefault("diff_esc_mask", jnp.zeros(y_star.shape[1], dtype=jnp.bool_))
    atm = AtmStatic(
        **_atm_fields,
        **{k[9:]: bool(d[k]) for k in d.files if k.startswith("atmbool__")},
    )
    net = chem_funs.NET_JAX
    ch4 = chem_funs.NETWORK.species_idx["CH4"]
    L0 = nz // 2

    def loss(y):  # log10 CH4 VMR at mid-column (matches the reference run)
        ymix = y / jnp.sum(y, axis=1, keepdims=True)
        return jnp.log10(ymix[L0, ch4])

    # This fixture's null_quality (bounded below) sits above the warning's 1e-3: the warning is expected here, and the
    # FD check below is what validates the magnitudes.
    with pytest.warns(UserWarning, match="null_quality"):
        dLdlnk, info = steady_state_reaction_sensitivity(
            loss,
            y_star,
            k_arr,
            atm,
            net,
            compo_array=compo,
            dz=dz,
            body_dt=1e7,
            return_info=True,
        )
    dLdlnk = np.asarray(dLdlnk)

    assert info["solver_map"] == "renorm"  # vulcan-jwst-tool writes this key
    assert info["fp_err"] < 1e-6, f"renorm y* is not a tight fixed point: {info['fp_err']:.2e}"
    # null_quality: the renormalized map conserves atoms only approximately
    # near the fixed point, so its atom-count vectors are only approximately
    # null. It tracks how tight the saved fixed point is (8e-3 and 7e-2 on two
    # builds of this fixture, the FD check below holding at 0.6% and 1.2%);
    # broken conservation reads O(1).
    assert info["null_quality"] < 0.2
    # Median twin residual stays out of the stagnation regime (calibrated twins
    # 0.05-0.29); one wandering twin is tolerated.
    assert float(np.median(info["resids"])) < 0.2, f"median resid {np.median(info['resids']):.2e}: stagnation regime"
    assert info["resid"] < 0.5, f"max twin resid {info['resid']:.2e}"
    assert info["ensemble_spread"] < 0.15, f"ensemble spread {info['ensemble_spread']:.2e}: twins disagree"
    # pair_antisym can read O(1) on FD-accurate rows: bound it only; the FD check below is the validation.
    assert 0.0 <= info["pair_antisym"] <= 1.1, info["pair_antisym"]
    assert np.all(np.isfinite(dLdlnk))

    # Sign and ranking are the most robust assertions.
    assert dLdlnk[13] < 0
    assert dLdlnk[14] > 0
    top = np.argsort(np.abs(dLdlnk[: net.nr + 1]))[::-1][:6]
    assert 13 in top or 14 in top, f"dominant CH4 reaction missing from top-6: {top}"

    # 3% bar: this fixture lands ~0.7% from FD.
    for r in (13, 14):
        rel = abs(dLdlnk[r] - HD189_FD_ANCHORS[r]) / abs(HD189_FD_ANCHORS[r])
        assert rel < 0.03, (
            f"r{r}: {dLdlnk[r]:+.3e} vs FD {HD189_FD_ANCHORS[r]:+.3e} (rel {rel:.2f}); "
            "the adjoint should be percent level"
        )
