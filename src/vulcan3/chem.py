"""Vectorised JAX chemistry RHS and Jacobian.

`y[nz, ni]` holds number densities (cm^-3), `M[nz]` the third-body density (cm^-3) and `k[nr+1, nz]` the rate constants,
1-based. The RHS is `make_chem_funs.build_chem_rhs`; this module packs the network and builds the analytical Jacobian,
plain or with the atom-conservation projection applied.

Public names: `NetworkArrays`, `JacProjection`, `to_jax`, `jac_projection_tables`, `chem_jac_analytical`,
`chem_jac_entries`, `chem_jac_projected`. Equations: docs/method.md.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

if TYPE_CHECKING:
    from .network import Network


__all__ = [
    "JacProjection",
    "NetworkArrays",
    "chem_jac_analytical",
    "chem_jac_entries",
    "chem_jac_projected",
    "jac_projection_tables",
    "to_jax",
]


@dataclasses.dataclass(frozen=True, eq=False)
class NetworkArrays:
    """Network stoichiometry packed for JAX.

    A pytree with `ni`/`nr` as static meta fields so jit/vmap don't retrace
    per network and `num_segments` stays concrete. `jac_terms` / `jac_place`
    are the analytical Jacobian's static gather tables (`_jac_gather_tables`),
    `jac_pow` its power slots (`_jac_pow_tables`).
    """

    ni: int
    nr: int
    reactant_idx: jnp.ndarray
    product_idx: jnp.ndarray
    reactant_stoich: jnp.ndarray
    product_stoich: jnp.ndarray
    is_three_body: jnp.ndarray
    jac_terms: tuple
    jac_place: jnp.ndarray
    jac_pow: tuple


jtu.register_dataclass(
    NetworkArrays,
    data_fields=[
        "reactant_idx",
        "product_idx",
        "reactant_stoich",
        "product_stoich",
        "is_three_body",
        "jac_terms",
        "jac_place",
        "jac_pow",
    ],
    meta_fields=["ni", "nr"],
)


def _jac_gather_tables(net: Network) -> tuple[tuple, jnp.ndarray]:
    """Return static tables behind `chem_jac_entries`.

    Every nonzero J[i, j] is a sum over the (reaction r, reactant slot s)
    pairs with species j in slot s and species i among r's reactants or
    products, of `signed stoich_i * drate_dy[r, s]`. The pairs are listed
    per entry in (r, s) order and bucketed by power-of-two padded length, so
    the assembly is a gather, one fixed-order sum per entry
    (`_left_to_right_sum_axis1`) and a final gather into the dense block: no
    scatter-add, hence one summation order on every backend and in every
    program (a GPU scatter-add is atomic and reorders run to run) and no
    chunked transient.
    Returns `(terms, place)`: `terms` is a tuple of `(r, s, coef)` int32 /
    int32 / float64 tables of shape (entries, width) with zero-coefficient
    pads, and `place[i * ni + j]` indexes the concatenated per-entry sums,
    with the index one past the end meaning a structural zero.
    """
    r_idx = np.asarray(net.reactant_idx)
    r_st = np.asarray(net.reactant_stoich)
    out_idx = np.concatenate([r_idx, np.asarray(net.product_idx)], axis=1)
    out_st = np.concatenate([-r_st, np.asarray(net.product_stoich)], axis=1)
    ni = net.ni
    terms: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    for r in range(r_idx.shape[0]):
        for sj in range(r_idx.shape[1]):
            if r_st[r, sj] <= 0 or r_idx[r, sj] >= ni:
                continue
            for si in range(out_idx.shape[1]):
                if out_st[r, si] == 0 or out_idx[r, si] >= ni:
                    continue
                key = (int(out_idx[r, si]), int(r_idx[r, sj]))
                terms.setdefault(key, []).append((r, sj, float(out_st[r, si])))
    keys = sorted(terms, key=lambda ij: (len(terms[ij]), ij))
    buckets = []
    start = 0
    while start < len(keys):
        width = 1 << (len(terms[keys[start]]) - 1).bit_length()
        end = start
        while end < len(keys) and len(terms[keys[end]]) <= width:
            end += 1
        r_tab = np.zeros((end - start, width), dtype=np.int32)
        s_tab = np.zeros_like(r_tab)
        c_tab = np.zeros(r_tab.shape, dtype=np.float64)
        for a, key in enumerate(keys[start:end]):
            for b, (r, sj, c) in enumerate(terms[key]):
                r_tab[a, b], s_tab[a, b], c_tab[a, b] = r, sj, c
        buckets.append(tuple(jnp.asarray(t) for t in (r_tab, s_tab, c_tab)))
        start = end
    place = np.full(ni * ni, len(keys), dtype=np.int32)
    for p, (i, j) in enumerate(keys):
        place[i * ni + j] = p
    return tuple(buckets), jnp.asarray(place)


def _jac_pow_tables(net: Network) -> tuple:
    """Return the reactant slots with stoich >= 2, the only ones `chem_jac_entries` raises to a power.

    `(r, s, place)`, with `place[r, s]` the slot's row in the per-slot power results and one past the end for every
    other slot.
    """
    st = np.asarray(net.reactant_stoich)
    r, s = np.nonzero(st >= 2)
    place = np.full(st.shape, r.size, dtype=np.int32)
    place[r, s] = np.arange(r.size, dtype=np.int32)
    return tuple(jnp.asarray(t, dtype=jnp.int32) for t in (r, s, place))


def to_jax(net: Network) -> NetworkArrays:
    """Pack a Network's relevant arrays into jnp form for the chemistry RHS.

    Parameters
    ----------
    net : Network
        The parsed network.

    Returns
    -------
    NetworkArrays
        Stoichiometry tables and the static Jacobian gather tables.
    """
    jac_terms, jac_place = _jac_gather_tables(net)
    return NetworkArrays(
        ni=int(net.ni),
        nr=int(net.nr),
        reactant_idx=jnp.asarray(net.reactant_idx, dtype=jnp.int64),
        product_idx=jnp.asarray(net.product_idx, dtype=jnp.int64),
        reactant_stoich=jnp.asarray(net.reactant_stoich, dtype=jnp.float64),
        product_stoich=jnp.asarray(net.product_stoich, dtype=jnp.float64),
        is_three_body=jnp.asarray(net.is_three_body, dtype=jnp.bool_),
        jac_terms=jac_terms,
        jac_place=jac_place,
        jac_pow=_jac_pow_tables(net),
    )


def _left_to_right_sum_axis1(x: jnp.ndarray) -> jnp.ndarray:
    """Sum over axis 1 (the term axis of a column table) in one fixed order.

    XLA may reorder a `reduce` per program; a fixed chain of adds keeps the batch and queue runners bit-identical.
    """
    acc = x[:, 0]
    for j in range(1, x.shape[1]):
        acc = acc + x[:, j]
    return acc


def chem_jac_entries(
    y: jnp.ndarray,  # [nz, ni]
    M: jnp.ndarray,  # [nz]
    k: jnp.ndarray,  # [nr+1, nz]
    net: NetworkArrays,
) -> jnp.ndarray:
    """Return the nonzero entries of the analytical Jacobian for a whole column.

    `chem_jac_analytical` gathers them into the dense blocks.

    Parameters
    ----------
    y : jnp.ndarray [nz, ni]
        Number densities, cm^-3.
    M : jnp.ndarray [nz]
        Total number density (third body), cm^-3.
    k : jnp.ndarray [nr + 1, nz]
        Rate constants in the units of `rates_jax.build_rate_array`, row 0 unused.
    net : NetworkArrays
        Active network.

    Returns
    -------
    jnp.ndarray [n_entries + 1, nz]
        Jacobian entries, s^-1, in `net.jac_place` row order; the last row is zero (the structural-zero slot).
    """
    nz = y.shape[0]
    # The layer axis trails every intermediate. Under the batched runner's
    # lane vmap that keeps (reaction, slot) major and (lane, layer)
    # contiguous, so each per-entry gather reads whole rows; a per-layer form
    # (the same operations with the layer axis leading, vmapped over layers)
    # has a (lane, layer, reaction, slot) layout that puts every gathered
    # element in its own memory sector (~4.6 ms a step at 396 lanes on a
    # GH200). Against that per-layer form on CPU: bitwise equal
    # on HD189; on W39b 39 of 1.19M entries one ulp apart, all <= 7e-19 of
    # their layer's peak.
    yp = jnp.concatenate([y.T, jnp.ones((1, nz), dtype=y.dtype)], axis=0)  # [ni+1, nz]
    st = net.reactant_stoich[:, :, None]  # [nr+1, max_terms, 1]

    y_r = yp[net.reactant_idx]  # [nr+1, max_terms, nz]
    # Only the stoich >= 2 slots (`net.jac_pow`) take a pow, at the exponents
    # the full-table form used; an f64 pow costs ~8 ns a call on x86-64 and
    # XLA re-evaluates it in every fused consumer. A stoich-1 factor is y: on
    # XLA:CPU (x86-64 and arm64 measured) pow(y, 1) returns y for every
    # normal y, and a subnormal y meets only multiplies, which XLA:CPU
    # flushes to the same signed zero, so this is bitwise the full-table form
    # there; on a GPU that is not measured (notes "Efficiency program").
    pr, ps, pplace = net.jac_pow
    y_p = y_r[pr, ps]  # [n_pow, nz]
    st_p = net.reactant_stoich[pr, ps][:, None]
    one = jnp.ones((1, nz), dtype=y.dtype)
    pow_st = jnp.concatenate([y_p**st_p, one], axis=0)[pplace]  # [nr+1, max_terms, nz]
    pow_st_m1 = jnp.concatenate([y_p ** (st_p - 1), one], axis=0)[pplace]
    factor_l = jnp.where(st >= 2, pow_st, jnp.where(st > 0, y_r, 1.0))

    # Leave-one-out product Π_{l != j} factor_l: the remaining factors
    # multiplied left to right in slot order (a fixed order, as for the sums).
    max_terms = net.reactant_idx.shape[1]
    leave_out_cols = []
    for j in range(max_terms):
        acc = None
        for slot in range(max_terms):
            if slot != j:
                acc = factor_l[:, slot] if acc is None else acc * factor_l[:, slot]
        leave_out_cols.append(jnp.ones_like(factor_l[:, 0]) if acc is None else acc)
    leave_out = jnp.stack(leave_out_cols, axis=1)

    # AD-safe power rule: `y_r ** 0` has a NaN jvp at y_r == 0 (clipped
    # cells), so stoich==1 gives a constant 1 and stoich>=2 an exponent >= 1.
    # Primal is bit-identical to y_r**(stoich-1); masks fold at trace time.
    pow_minus_one = jnp.where(
        st >= 2,
        pow_st_m1,
        jnp.where(st == 1, 1.0, 0.0),
    )
    drate_dy = st * pow_minus_one * leave_out * k[:, None, :]
    drate_dy = jnp.where(net.is_three_body[:, None, None], drate_dy * M, drate_dy)

    entry_sums = [_left_to_right_sum_axis1(coef[:, :, None] * drate_dy[r, s]) for r, s, coef in net.jac_terms]
    zero = jnp.zeros((1, nz), dtype=drate_dy.dtype)
    return jnp.concatenate([*entry_sums, zero], axis=0)


def chem_jac_analytical(
    y: jnp.ndarray,  # [nz, ni]
    M: jnp.ndarray,  # [nz]
    k: jnp.ndarray,  # [nr+1, nz]
    net: NetworkArrays,
) -> jnp.ndarray:
    """Stoichiometry-driven chemistry Jacobian for a whole column.

    J[z, i, j] = Σ_r sign_i * stoich_i * (∂rate[r, z]/∂y[z, j]), built from the network tables
    without `jacrev`'s ni reverse-mode passes (`chem_jac_entries` placed densely).

    Parameters
    ----------
    y : jnp.ndarray [nz, ni]
        Number densities, cm^-3.
    M : jnp.ndarray [nz]
        Total number density (third body), cm^-3.
    k : jnp.ndarray [nr + 1, nz]
        Rate constants in the units of `rates_jax.build_rate_array`, row 0 unused.
    net : NetworkArrays
        Active network.

    Returns
    -------
    jnp.ndarray [nz, ni, ni]
        Per-layer Jacobian of the chemical tendency, s^-1.
    """
    nz, ni = y.shape[0], net.ni
    dense = chem_jac_entries(y, M, k, net)[net.jac_place]  # [ni*ni, nz]
    return jnp.moveaxis(dense.reshape(ni, ni, nz), -1, 0)


@dataclasses.dataclass(frozen=True, eq=False)
class JacProjection:
    """Static tables that apply the atom-conservation projection on the Jacobian's entry table.

    `terms` holds `(idx, coef)` int32 / float64 tables of shape (rows, width), bucketed by power-of-two padded length
    like `NetworkArrays.jac_terms`: residual row `(a, j)` sums `coef * entries[idx]` left to right, and
    `residual[unperm]` puts the rows in atom-major order. Reservoir row `r` then takes
    `entries[base] - sum_a inv_counts[a, r] * residual[a]`, appended after the entries, and `place` builds the dense
    block from the extended table. `n_entries` (static) is the entry count of the network the tables index.
    """

    n_entries: int
    terms: tuple
    unperm: jnp.ndarray
    base: jnp.ndarray
    place: jnp.ndarray
    inv_counts: jnp.ndarray


jtu.register_dataclass(
    JacProjection, data_fields=["terms", "unperm", "base", "place", "inv_counts"], meta_fields=["n_entries"]
)


def _n_entries(net: NetworkArrays) -> int:
    return sum(int(c.shape[0]) for _, _, c in net.jac_terms)


def jac_projection_tables(
    net: NetworkArrays, atom_counts: np.ndarray, reservoir_idx: np.ndarray, inv_reservoir_counts: np.ndarray
) -> JacProjection:
    """Build the tables `chem_jac_projected` needs, from a concrete (untraced) network.

    Parameters
    ----------
    net : NetworkArrays
        The network, with concrete gather tables.
    atom_counts : np.ndarray [ni, n_atoms]
        Atoms per species, for the conserved atoms.
    reservoir_idx : np.ndarray [n_res]
        Species index of each atom's reservoir.
    inv_reservoir_counts : np.ndarray [n_atoms, n_res]
        Inverse of `atom_counts[reservoir_idx]`.

    Returns
    -------
    JacProjection
        The residual chains, the reservoir rows' base entries and the extended placement.

    Raises
    ------
    ValueError
        If no atom is conserved or `inv_reservoir_counts` is not square in the atom count.
    """
    ni = net.ni
    n_entries = _n_entries(net)  # row n_entries is the structural zero
    place = np.asarray(net.jac_place).reshape(ni, ni)
    counts = np.asarray(atom_counts, dtype=np.float64)
    n_atoms = counts.shape[1]
    if n_atoms == 0 or np.shape(inv_reservoir_counts) != (n_atoms, n_atoms):
        raise ValueError(
            f"atom_counts has {n_atoms} atoms and inv_reservoir_counts shape {np.shape(inv_reservoir_counts)}: "
            "the projection needs at least one atom and a square inverse; leave it off when nothing is conserved"
        )
    # Every entry of column j enters every atom's chain, zero counts included: a non-finite entry then reaches all the
    # reservoir rows, as it did through the dense `atom_counts` product (0 * inf is nan).
    terms = {
        (a, j): [(int(place[i, j]), float(counts[i, a])) for i in range(ni) if place[i, j] != n_entries]
        for a in range(n_atoms)
        for j in range(ni)
    }
    keys = sorted(terms, key=lambda aj: (len(terms[aj]), aj))
    buckets = []
    start = 0
    while start < len(keys):
        width = 1 << (max(len(terms[keys[start]]), 1) - 1).bit_length()
        end = start
        while end < len(keys) and len(terms[keys[end]]) <= width:
            end += 1
        idx = np.full((end - start, width), n_entries, dtype=np.int32)
        coef = np.zeros(idx.shape, dtype=np.float64)
        for row, key in enumerate(keys[start:end]):
            for slot, (e, c) in enumerate(terms[key]):
                idx[row, slot], coef[row, slot] = e, c
        buckets.append((jnp.asarray(idx), jnp.asarray(coef)))
        start = end
    row_of = {key: row for row, key in enumerate(keys)}
    unperm = np.asarray([row_of[(a, j)] for a in range(n_atoms) for j in range(ni)], dtype=np.int32)
    res = np.asarray(reservoir_idx, dtype=np.int64)
    new_place = place.copy()
    new_place[res, :] = n_entries + 1 + np.arange(res.size * ni).reshape(res.size, ni)
    return JacProjection(
        n_entries=n_entries,
        terms=tuple(buckets),
        unperm=jnp.asarray(unperm),
        base=jnp.asarray(place[res].reshape(-1)),
        place=jnp.asarray(new_place.reshape(-1)),
        inv_counts=jnp.asarray(inv_reservoir_counts, dtype=jnp.float64),
    )


def chem_jac_projected(
    y: jnp.ndarray,  # [nz, ni]
    M: jnp.ndarray,  # [nz]
    k: jnp.ndarray,  # [nr+1, nz]
    net: NetworkArrays,
    proj: JacProjection,
) -> jnp.ndarray:
    """Chemistry Jacobian with the atom-conservation projection applied to its reservoir rows.

    The same projection as adding `-inv_counts^T atom_counts^T J` to the reservoir rows of the dense block, computed
    on the entry table: each (atom, column) residual is a left-to-right sum over the column's entries, and the
    corrected reservoir rows become new entries, so one gather builds the block. No dense product and no scatter-add,
    hence one summation order in every program.

    Parameters
    ----------
    y : jnp.ndarray [nz, ni]
        Number densities, cm^-3.
    M : jnp.ndarray [nz]
        Total number density (third body), cm^-3.
    k : jnp.ndarray [nr + 1, nz]
        Rate constants in the units of `rates_jax.build_rate_array`, row 0 unused.
    net : NetworkArrays
        Active network; the network `proj` was built from.
    proj : JacProjection
        Tables from `jac_projection_tables`.

    Returns
    -------
    jnp.ndarray [nz, ni, ni]
        Per-layer projected Jacobian of the chemical tendency, s^-1.

    Raises
    ------
    ValueError
        If `proj` was built for a network with another block size or entry count.
    """
    nz, ni = y.shape[0], net.ni
    # Shapes are all a traced `net` offers: a network with the same entry count but another layout is not caught.
    if net.jac_place.shape != proj.place.shape or _n_entries(net) != proj.n_entries:
        raise ValueError(
            f"projection tables for {proj.place.shape[0]} block cells and {proj.n_entries} entries, network with "
            f"{net.jac_place.shape[0]} and {_n_entries(net)}: build them from this network with jac_projection_tables"
        )
    entries = chem_jac_entries(y, M, k, net)  # [n_entries + 1, nz]
    sums = [_left_to_right_sum_axis1(coef[:, :, None] * entries[idx]) for idx, coef in proj.terms]
    n_atoms, n_res = proj.inv_counts.shape
    residual = jnp.concatenate(sums, axis=0)[proj.unperm].reshape(n_atoms, ni, nz)
    rows = []
    for r in range(n_res):
        acc = proj.inv_counts[0, r] * residual[0]
        for a in range(1, n_atoms):
            acc = acc + proj.inv_counts[a, r] * residual[a]
        rows.append(-acc)
    reservoir_rows = entries[proj.base] + jnp.concatenate(rows, axis=0)  # [n_res * ni, nz]
    dense = jnp.concatenate([entries, reservoir_rows], axis=0)[proj.place]  # [ni*ni, nz]
    return jnp.moveaxis(dense.reshape(ni, ni, nz), -1, 0)
