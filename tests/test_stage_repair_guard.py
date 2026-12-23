"""Guard on the Ros2 stage repair (`jax_step._REPAIR_MAX_CELL_FRAC`).

The repair puts each atom's stage defect on a fixed reservoir (H2, H2O, CO,
N2, H2S); where that carrier is a trace the correction exceeds the cell and
is skipped, leaving the layer's budget to the certificate's element-budget
term. Pins: (1) on W39b layers 100-149 no H2S cell goes negative where the
raw solve is positive, and the unguarded repair does invert one
(subprocess: SNCHO is import-frozen); (2) on HD189 at dt 1e6 the guard
clamps only dissociated carriers. `0.0` is the raw solve, `inf` the
unguarded repair.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pytest
from _helpers import load_adj_state, run_child
from gen_fixtures import built_on

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data"
W39B_FIXTURE = DATA / "adj_state_w39b.npz"
BUILT_ON = built_on("adj_state_w39b.npz")
S_NETWORK = "thermo/SNCHO_photo_network_2025.txt"
# W39b layers where H2S is a trace, not a reservoir (VMR <= 1.3e-9 on the
# 2025-network fixture; 83-94 on the 2021 network)
BAND = slice(100, 150)
_GAMMA = 1.0 + 2.0**-0.5

# How many band cells the unguarded repair inverts depends on the fixture's
# column and host, so the non-vacuity pin runs only on a fixture built and
# run on PINNED_MACHINE; the guard's own pin (no inverted cell) runs
# everywhere.
PINNED_MACHINE = "arm64"


def stage_arrays(fixture: str, cfg_name: str, dt: float, frac: float):
    """(y, k1, k2) of one Ros2 step from a saved converged state, with the repair guard set to `frac`.

    Also imported by the SNCHO child below.
    """
    import jax.numpy as jnp

    from vulcan3 import jax_step

    atm, net, y, k_arr = load_adj_state(fixture, cfg_name)
    saved, jax_step._REPAIR_MAX_CELL_FRAC = jax_step._REPAIR_MAX_CELL_FRAC, frac
    try:
        k1, k2, _, _ = jax_step._ros2_stages(y, k_arr, jnp.float64(dt), atm, net, None)
    finally:
        jax_step._REPAIR_MAX_CELL_FRAC = saved
    return (np.asarray(y, dtype=np.float64), np.asarray(k1, dtype=np.float64), np.asarray(k2, dtype=np.float64))


def step_solution(y, k1, k2):
    return y + (3.0 / (2.0 * _GAMMA)) * k1 + (1.0 / (2.0 * _GAMMA)) * k2


# The child selects SNCHO (network) and an S-bearing atom_list before the first
# vulcan3 import, then reuses this module's helper. It prints, per dt, how
# many band H2S cells the guarded and the unguarded repair flip negative.
_CHILD = r"""
import json, os, sys
os.environ["VULCAN3_ATOM_LIST"] = "H,O,C,N,S"
repo = sys.argv[1]
sys.path.insert(0, os.path.join(repo, "tests"))
from test_stage_repair_guard import BAND, stage_arrays, step_solution
from vulcan3 import jax_step

out = {}
for dt in (1e8, 1e11):
    y, k1, k2 = stage_arrays("adj_state_w39b.npz", "W39b", dt, 0.0)
    raw = step_solution(y, k1, k2)
    import vulcan3.chem_funs as cf
    h2s = cf.spec_list.index("H2S")
    counts = {}
    guarded = jax_step._REPAIR_MAX_CELL_FRAC
    for tag, frac in (("guarded", guarded), ("unguarded", float("inf"))):
        y, k1, k2 = stage_arrays("adj_state_w39b.npz", "W39b", dt, frac)
        sol = step_solution(y, k1, k2)
        flipped = (sol[BAND, h2s] < 0.0) & (raw[BAND, h2s] > 0.0)
        counts[tag] = int(flipped.sum())
    out[repr(dt)] = counts
print("COUNTS " + json.dumps(out))
"""


@pytest.fixture(scope="module")
def w39b_band_counts():
    """{dt: {"guarded": n, "unguarded": n}} from one SNCHO child run."""
    res = run_child(_CHILD, network=S_NETWORK, label="stage-repair guard (W39b)")
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("COUNTS "))
    return {float(dt): c for dt, c in json.loads(line[len("COUNTS ") :]).items()}


_NEEDS_W39B = pytest.mark.skipif(
    not W39B_FIXTURE.is_file(),
    reason="W39b fixture missing (npz artifacts are gitignored)",
)


@_NEEDS_W39B
@pytest.mark.slow
def test_guard_keeps_the_w39b_trace_carrier_band_positive(w39b_band_counts):
    for dt, counts in w39b_band_counts.items():
        assert counts["guarded"] == 0, (dt, counts)


@_NEEDS_W39B
@pytest.mark.skipif(
    BUILT_ON != PINNED_MACHINE or platform.machine() != BUILT_ON,
    reason=(
        "non-vacuity NOT checked: the unguarded inversion count is pinned only "
        f"on a fixture built and run on {PINNED_MACHINE!r}; this fixture was "
        f"built on {BUILT_ON!r}, running on {platform.machine()!r}"
    ),
)
def test_unguarded_repair_inverts_the_w39b_band(w39b_band_counts):
    """Non-vacuity: without the guard the band inverts at one of the two dt.

    On the 2025-network fixture it does at 1e8, on the 2021 one at 1e11.
    """
    assert max(c["unguarded"] for c in w39b_band_counts.values()) >= 1, w39b_band_counts


@pytest.mark.skipif(
    not (DATA / "adj_state_hd189.npz").is_file(),
    reason="HD189 fixture missing (npz artifacts are gitignored)",
)
@pytest.mark.slow
def test_guard_clamps_only_trace_carrier_cells_of_the_hd189_column():
    """At dt 1e6 the p99 per-cell correction ratio stays under 1.1e-2.

    The guard clamps only carriers below VMR 1e-10, and stage 1 is unchanged on every other cell.
    """
    from vulcan3 import jax_step

    args = ("adj_state_hd189.npz", "default", 1e6)
    y, g1, _ = stage_arrays(*args, jax_step._REPAIR_MAX_CELL_FRAC)
    _, u1, _ = stage_arrays(*args, float("inf"))
    _, raw1, _ = stage_arrays(*args, 0.0)
    ridx = np.asarray(jax_step._CHEM_RESERVOIR_IDX)

    # frac 0.0 drops every correction, so the unguarded stage minus it IS the
    # correction, and the guard's own denominator is max(cell, |raw stage|).
    ratio = np.abs(u1[:, ridx] - raw1[:, ridx]) / np.maximum(y[:, ridx], np.abs(raw1[:, ridx]))
    p99 = np.percentile(ratio, 99)
    assert p99 <= 1.1e-2, f"corrections grew on a healthy column: p99 {p99:.3e}"

    clamped = g1[:, ridx] != u1[:, ridx]
    vmr = (y / y.sum(axis=1, keepdims=True))[:, ridx]
    worst = float(np.max(vmr[clamped], initial=0.0))
    assert worst < 1e-10, f"the guard clamped a real carrier: {int(clamped.sum())} cells, worst carrier VMR {worst:.3e}"
    fired = np.zeros_like(g1, dtype=bool)
    fired[:, ridx] = clamped
    assert np.array_equal(g1[~fired], u1[~fired]), "the guard moved a stage-1 cell it did not clamp"
    assert not np.array_equal(g1, raw1), "repair is inert here (vacuous test)"


@pytest.mark.parametrize(("share", "kept"), [(0.2, True), (1.0e-4, False)])
def test_an_over_cell_correction_is_dropped_only_on_a_trace_carrier(share, kept):
    """A correction larger than its H2O cell is applied where H2O holds 20% of the O, dropped where it holds 1e-4.

    Dropping it on a main carrier leaks the element at every step (the hot-bottom sulfur gain in notes "Stage repair
    and element budget"); on a trace carrier it would drive the cell negative. No transport, so the repair is the
    defect over c0.
    """
    import jax.numpy as jnp

    from vulcan3 import jax_step
    from vulcan3.chem_funs import spec_list

    nz, ni = 3, len(spec_list)
    o, h2o, co, h2 = (spec_list.index(sp) for sp in ("O", "H2O", "CO", "H2"))
    y = jnp.zeros((nz, ni)).at[:, h2].set(1.0e15).at[:, h2o].set(share * 1.0e10).at[:, co].set((1.0 - share) * 1.0e10)
    excess = 2.0 * share * 1.0e10  # twice the H2O cell: over the cap
    k = jnp.zeros((nz, ni)).at[:, o].set(excess)  # an O atom from nowhere: the stage defect
    zeros = jnp.zeros((nz, ni))
    c0 = jnp.float64(1.0)
    n_tot = jnp.sum(y, axis=1, keepdims=True)
    out = jax_step._repair_stage(k, zeros, c0, zeros, zeros[:-1], zeros[:-1], None, n_tot, y)
    defect = jax_step._stage_defect(out, zeros, c0, zeros, zeros[:-1], zeros[:-1])
    o_col = jax_step.IMPORT_ATOM_LIST.index("O")
    if kept:
        np.testing.assert_allclose(np.asarray(out[:, h2o]), -excess, rtol=1e-12)
        assert float(np.max(np.abs(np.asarray(defect)[:, o_col]))) < 1e-12 * excess
    else:
        np.testing.assert_array_equal(np.asarray(out[:, h2o]), 0.0)


@pytest.mark.parametrize(
    ("pin", "reacts", "conserved"),
    [
        ("H2O", True, [{"H": 1, "O": -2}, {"C": 1}, {"N": 1}]),
        ("NH3", True, [{"H": 1, "N": -3}, {"O": 1}, {"C": 1}]),
        ("C", True, [{"H": 1}, {"O": 1}, {"N": 1}]),
        ("NH3", False, [{"H": 1}, {"O": 1}, {"C": 1}, {"N": 1}]),  # as a condensate once condensation is off
    ],
)
def test_a_pinned_layer_conserves_what_the_pinned_species_cannot_carry_away(pin, reacts, conserved):
    """The stage defect goes to zero below the pins, and in the pinned layers up to whole pinned molecules.

    A repair that skips a pinned layer leaks every element there at large steps. One that keeps only the elements the
    pin does not carry still leaks H2 under frozen water, and the hydrostatic rebalance then inflates the rest.
    """
    import jax.numpy as jnp

    from vulcan3 import jax_step
    from vulcan3.chem_funs import spec_list

    nz, ni, free = 12, len(spec_list), 5  # layers 0 to free - 1 carry no pin
    rng = np.random.default_rng(0)
    y = jnp.full((nz, ni), 1.0e12)
    fix_mask = jnp.zeros((nz, ni), dtype=bool).at[free:, spec_list.index(pin)].set(True)
    c0 = jnp.float64(1.0e-8)
    up, down = (jnp.asarray(rng.uniform(1.0e-7, 2.0e-7, size=(nz - 1, ni))) for _ in range(2))
    diag = jnp.zeros((nz, ni)).at[:-1].add(-up).at[1:].add(-down)
    k = jnp.where(fix_mask, 0.0, jnp.asarray(rng.normal(size=(nz, ni)) * 1.0e6))  # noise: a defect in every layer
    b_tr = jnp.where(fix_mask, 1.0e6, 0.0)  # transport into the pinned cells, which the step drops
    bands = (b_tr, c0, diag, up, down)
    reacting = jnp.full((nz, ni), reacts)
    out = jax_step._repair_stage(k, *bands, fix_mask, jnp.sum(y, axis=1, keepdims=True), y, reacting)

    before, scale = (np.asarray(a) for a in jax_step._stage_defect(k, *bands, with_scale=True, fix_mask=fix_mask))
    after = np.asarray(jax_step._stage_defect(out, *bands, fix_mask=fix_mask))
    combos = np.array([[c.get(atom, 0) for atom in jax_step.IMPORT_ATOM_LIST] for c in conserved], dtype=float)
    for layers, w in ((slice(free), np.eye(len(jax_step.IMPORT_ATOM_LIST))), (slice(free, None), combos)):
        size = scale[layers] @ np.abs(w).T
        assert np.min(np.abs(before[layers] @ w.T) / size) > 1.0e-6, "no defect to repair (vacuous test)"
        assert np.max(np.abs(after[layers] @ w.T) / size) < 1.0e-12
    np.testing.assert_allclose(np.asarray(out)[np.asarray(fix_mask)], 0.0, atol=1.0e-6)  # k is of order 1e6


@pytest.mark.parametrize(("pin", "products"), [("H2O", ("H2", "O")), ("NH3", ("NH2", "H"))])
def test_molecules_a_pinned_layer_makes_or_uses_are_left_alone(pin, products):
    """What a frozen molecule breaks into is no defect, also where one element alone is under the absolute floor."""
    import jax.numpy as jnp

    from vulcan3 import jax_step
    from vulcan3.chem_funs import spec_list
    from vulcan3.config import REPAIR_ABS_FLOOR

    nz, ni = 3, len(spec_list)
    y = jnp.full((nz, ni), 1.0e12)
    n_tot = jnp.sum(y, axis=1, keepdims=True)
    split = 0.7 * REPAIR_ABS_FLOOR * n_tot[0, 0]  # one O or N is under the floor, its hydrogen over it
    k = jnp.zeros((nz, ni)).at[:, jnp.asarray([spec_list.index(sp) for sp in products])].set(split)
    fix_mask = jnp.zeros((nz, ni), dtype=bool).at[:, spec_list.index(pin)].set(True)
    zeros = jnp.zeros((nz, ni))
    out = jax_step._repair_stage(k, zeros, jnp.float64(1.0), zeros, zeros[:-1], zeros[:-1], fix_mask, n_tot, y)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(k))
