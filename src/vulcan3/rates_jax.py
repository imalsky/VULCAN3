"""Rate-coefficient build: `T -> k_arr`, on the AD graph.

Setup and gradients run the same code: the forward forms (modified Arrhenius, Lindemann falloff with k_inf, bare 3-body,
and the one hardcoded Troe expression for `OH + CH3 + M -> CH3OH + M`), the Moses+2005 low-T caps, and the NASA-9 Gibbs
reverse-rate path. Photo, conden and ion slots are zero here and filled at runtime; the 3-body [M] factor is applied in
the chemistry RHS, with M = p / (k_B T) fixed at setup, as in VULCAN 2.

Output is `k[nr+1, nz]` with 1-based reaction indexing (row 0 unused).
:func:`setup_var_k` freezes it to NumPy on `var.k_arr`; a gradient calls
:func:`build_rate_array` directly, where the Arrhenius coefficients
(`rate_coeffs=`) and the NASA-9 table are differentiable inputs.

Units: CGS throughout: T in K, pressure in dyn cm^-2, number density in cm^-3, length in cm, time in s.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import jax.numpy as jnp
import numpy as np

from ._paths import resolve_data_path
from .gibbs import _NASA9_BRANCH_T, CORR, load_nasa9

if TYPE_CHECKING:
    import types
    from collections.abc import Iterable
    from pathlib import Path

    from .config import Config
    from .network import Network

__all__ = [
    "K_COLL",
    "K_eq_array",
    "apply_collision_limit",
    "apply_lowT_caps",
    "apply_photo_remove",
    "apply_remove_list",
    "build_rate_array",
    "compute_forward_k",
    "fill_reverse_k",
    "gibbs_sp_vector",
    "setup_var_k",
    "thermo_dir",
]

# A NumPy table stays NumPy, a JAX table stays JAX.
_ArrayT = TypeVar("_ArrayT", np.ndarray, jnp.ndarray)

# Clip on the Gibbs exponent before exp() in K_eq_array, just under the
# largest finite float64 exp() argument (log(finfo.max) = 709.78). A clipped K
# is finite, so k_rev = k_fwd/K is tiny but positive where an overflow would
# give 0; the clip keeps the jvp of k_fwd/K off inf/inf = NaN on cold columns.
_EXP_ARG_MAX = 709.0

# Moses+2005 low-T rate caps, master's lim_lowT_rates (exoclime@80f75b9
# op.py:320-340): at T <= T_max (K) the post-Lindemann forward slot takes the
# cap. CH3's cap is the Lindemann form k0 / (1 + k0 M / kinf) with
# kinf = 2.06e-10 T^-0.4 (op.py:322-328); the other two are constants
# (op.py:330-340).
_LOWT_CAP_CH3 = ("H + CH3 + M -> CH4 + M", 277.5, 6.0e-29)  # (rxn, T_max, k0)
_LOWT_CAP_CONST = (  # (rxn, T_max, k_cap)
    ("H + C2H4 + M -> C2H5 + M", 300.0, 3.7e-30),
    ("H + C2H5 + M -> C2H6 + M", 200.0, 2.49e-27),
)


def thermo_dir(network_file: str) -> Path:
    """`thermo/` beside the network file.

    The rate build and the equilibrium seed read one NASA-9 table from one place.

    Parameters
    ----------
    network_file : str
        The network file, resolved by `resolve_data_path`.

    Returns
    -------
    Path
        The directory holding ``NASA9/``.

    Raises
    ------
    FileNotFoundError
        If the network's folder holds no ``NASA9/``.
    """
    beside = resolve_data_path(network_file).parent
    if not (beside / "NASA9").is_dir():
        raise FileNotFoundError(
            f"no NASA9/ folder beside the network {network_file!r} (looked in {beside}). "
            "Keep the network in a thermo folder that holds its NASA9 data."
        )
    return beside


def _arrhenius(a: jnp.ndarray, n: jnp.ndarray, E: jnp.ndarray, T: jnp.ndarray) -> jnp.ndarray:
    return a * T**n * jnp.exp(-E / T)


def _troe_OH_CH3(T: jnp.ndarray, M: jnp.ndarray) -> jnp.ndarray:
    """Hardcoded Troe form for OH + CH3 + M -> CH3OH + M.

    Visscher & Moses 2011 eqs 13-14 (log10 width; upstream op.py:204-205 uses ln) with the eq 24-26 fits of Jasper
    et al. 2007.
    """
    k0 = 1.932e3 * T**-9.88 * jnp.exp(-7544.0 / T) + 5.109e-11 * T**-6.25 * jnp.exp(-1433.0 / T)
    kinf = 1.031e-10 * T**-0.018 * jnp.exp(16.74 / T)
    Fc = 0.1855 * jnp.exp(-T / 155.8) + 0.8145 * jnp.exp(-T / 1675.0) + jnp.exp(-4531.0 / T)
    nn = 0.75 - 1.27 * jnp.log10(Fc)
    ff = Fc ** (1.0 / (1.0 + (jnp.log10(k0 * M / kinf) / nn) ** 2))
    return k0 / (1.0 + k0 * M / kinf) * ff


def _col(x: np.ndarray) -> jnp.ndarray:
    """(nr+1,) network array -> (nr+1, 1) jnp float column for broadcasting."""
    return jnp.asarray(np.asarray(x, dtype=np.float64))[:, None]


def compute_forward_k(
    net: Network,
    T: jnp.ndarray,
    M: jnp.ndarray,
    *,
    a: jnp.ndarray | None = None,
    n: jnp.ndarray | None = None,
    E: jnp.ndarray | None = None,
    a_inf: jnp.ndarray | None = None,
    n_inf: jnp.ndarray | None = None,
    E_inf: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Vectorized forward rates.

    Reverse slots (even indices) are zero here and filled by
    :func:`fill_reverse_k`; photo / ion / conden slots are
    zero and filled at runtime.

    The six Arrhenius/Lindemann coefficient arrays default to the network's
    static values; pass any as a (nr+1,) JAX array to differentiate the rates
    w.r.t. rate-coefficient uncertainty (`jvp`/`grad`). The one hardcoded Troe
    row (OH+CH3) is not overridable (its constants stay fixed).

    Parameters
    ----------
    net : Network
        The parsed network.
    T : jnp.ndarray [nz]
        Temperature, K.
    M : jnp.ndarray [nz]
        Total number density, cm^-3, for the falloff rows.
    a : jnp.ndarray [nr + 1] or None, optional
        Low-pressure prefactor of `k = a T^n exp(-E/T)`; None, here and below, takes the network's.
    n : jnp.ndarray [nr + 1] or None, optional
        Low-pressure temperature exponent.
    E : jnp.ndarray [nr + 1] or None, optional
        Low-pressure activation temperature, K.
    a_inf : jnp.ndarray [nr + 1] or None, optional
        High-pressure prefactor.
    n_inf : jnp.ndarray [nr + 1] or None, optional
        High-pressure temperature exponent.
    E_inf : jnp.ndarray [nr + 1] or None, optional
        High-pressure activation temperature, K.

    Returns
    -------
    jnp.ndarray [nr + 1, nz]
        Forward rate constants, cm^(3(m-1)) s^-1 for a row of m density factors (M included, which the RHS applies);
        zero in reverse, photo, ion and conden slots and row 0.

    Raises
    ------
    ValueError
        If `T` and `M` differ in shape.
    """
    if jnp.shape(M) != jnp.shape(T):
        raise ValueError(
            f"T and M must be the same shape; got T {jnp.shape(T)} and M "
            f"{jnp.shape(M)}. A length-1 M would broadcast silently over the "
            "column and give every layer the bottom layer's density."
        )
    T = jnp.asarray(T)[None, :]  # (1, nz)
    M = jnp.asarray(M)[None, :]

    def _ovr(val: jnp.ndarray | None, default: np.ndarray) -> jnp.ndarray:
        return _col(default) if val is None else jnp.asarray(val)[:, None]

    a, n, E = _ovr(a, net.a), _ovr(n, net.n), _ovr(E, net.E)
    a_inf, n_inf, E_inf = (
        _ovr(a_inf, net.a_inf),
        _ovr(n_inf, net.n_inf),
        _ovr(E_inf, net.E_inf),
    )

    arr = _arrhenius(a, n, E, T)  # plain Arrhenius (a==0 -> 0)
    kinf = _arrhenius(a_inf, n_inf, E_inf, T)
    # k_inf == 0 is the zero-rate limit, not a low-pressure rate: with the
    # guard value alone the falloff row would read `arr / (1 + arr*M)`.
    kinf_safe = jnp.where(kinf > 0, kinf, 1.0)
    lindemann = jnp.where(kinf > 0, arr / (1.0 + arr * M / kinf_safe), 0.0)
    has_kinf = jnp.asarray(np.asarray(net.has_kinf, dtype=bool))[:, None]
    general = jnp.where(has_kinf, lindemann, arr)

    # The parser admits only the OH + CH3 + M Troe row to the special section.
    is_special = jnp.asarray(np.asarray(net.is_special, dtype=bool))[:, None]
    k = jnp.where(is_special, _troe_OH_CH3(T, M), general)

    # Keep only thermal forward slots; zero photo/ion/conden/non-forward.
    thermal_fwd = net.is_forward & ~net.is_photo & ~net.is_ion & ~net.is_conden
    keep = jnp.asarray(np.asarray(thermal_fwd, dtype=bool))[:, None]
    return jnp.where(keep, k, 0.0)


def apply_lowT_caps(net: Network, k_fwd: jnp.ndarray, T: jnp.ndarray, M: jnp.ndarray) -> jnp.ndarray:
    """Apply the three Moses+2005 low-T recombination caps.

    Callers gate on `cfg.use_lowT_limit_rates`, used for cool-atmosphere networks.

    Caps the three forward rows when present in `net`, gated by a temperature
    threshold via `jnp.where`. The cap branch is a T-independent constant for
    C2H4/C2H5 (so dk/dT = 0 below threshold) and a Lindemann form for CH3; the
    tangent is non-smooth only exactly at the threshold (a measure-zero kink),
    smooth on either side.

    Parameters
    ----------
    net : Network
        The parsed network.
    k_fwd : jnp.ndarray [nr + 1, nz]
        Forward rate constants, units as `build_rate_array`.
    T : jnp.ndarray [nz]
        Temperature, K.
    M : jnp.ndarray [nz]
        Total number density, cm^-3.

    Returns
    -------
    jnp.ndarray [nr + 1, nz]
        `k_fwd` with the capped rows replaced below their thresholds.
    """
    Tz = jnp.asarray(T)
    Mz = jnp.asarray(M)
    # Locate the cap rows on the host (Rf is static); first forward slot each.
    rows: dict[str, int] = {}
    for i in range(1, net.nr + 1, 2):
        if net.is_forward[i]:
            rows.setdefault(net.Rf.get(i, ""), i)

    k = k_fwd
    rxn, t_max, k0 = _LOWT_CAP_CH3
    row = rows.get(rxn)
    if row is not None:
        kinf = 2.06e-10 * Tz**-0.4
        cap = k0 / (1.0 + k0 * Mz / kinf)
        k = k.at[row].set(jnp.where(Tz <= t_max, cap, k[row]))
    for rxn, t_max, k_cap in _LOWT_CAP_CONST:
        row = rows.get(rxn)
        if row is not None:
            k = k.at[row].set(jnp.where(Tz <= t_max, k_cap, k[row]))
    return k


def gibbs_sp_vector(coeffs: np.ndarray | jnp.ndarray, T: jnp.ndarray) -> jnp.ndarray:
    """g_sp/(RT) per species per layer.

    `coeffs` may be a NumPy array (the static thermo) or a JAX array/tracer:
    `jnp.asarray` (not `np.asarray`) keeps it on the graph so reverse rates are
    differentiable w.r.t. the NASA-9 coefficients.

    Parameters
    ----------
    coeffs : np.ndarray or jnp.ndarray [ni, 2, 10]
        NASA-9 coefficients, low-T (T < 1000 K) then high-T set.
    T : jnp.ndarray [nz]
        Temperature, K.

    Returns
    -------
    jnp.ndarray [ni, nz]
        Dimensionless Gibbs energy g/(RT).
    """
    c = jnp.asarray(coeffs, dtype=jnp.float64)
    a_low, a_high = c[:, 0, :], c[:, 1, :]
    Tg = jnp.asarray(T)[None, :]

    def _g(a: jnp.ndarray) -> jnp.ndarray:
        return (
            -a[:, 0:1] / Tg**2
            + a[:, 1:2] * jnp.log(Tg) / Tg
            + a[:, 2:3]
            + a[:, 3:4] * Tg / 2.0
            + a[:, 4:5] * Tg**2 / 3.0
            + a[:, 5:6] * Tg**3 / 4.0
            + a[:, 6:7] * Tg**4 / 5.0
            + a[:, 8:9] / Tg
        ) - (
            -a[:, 0:1] / Tg**2 / 2.0
            - a[:, 1:2] / Tg
            + a[:, 2:3] * jnp.log(Tg)
            + a[:, 3:4] * Tg
            + a[:, 4:5] * Tg**2 / 2.0
            + a[:, 5:6] * Tg**3 / 3.0
            + a[:, 6:7] * Tg**4 / 4.0
            + a[:, 9:10]
        )

    mask_low = (jnp.asarray(T) < _NASA9_BRANCH_T)[None, :]
    return jnp.where(mask_low, _g(a_low), _g(a_high))


def K_eq_array(net: Network, gibbs_sp: jnp.ndarray, T: jnp.ndarray) -> jnp.ndarray:
    """Equilibrium constants per forward reaction. Vectorized.

    Slots without a thermal reverse (photo/ion/conden/radiative, beyond
    `stop_rev_indx`) are 1 -- a sentinel so the reverse-fill divide is safe.

    Parameters
    ----------
    net : Network
        The parsed network.
    gibbs_sp : jnp.ndarray [ni, nz]
        g/(RT) per species, from `gibbs_sp_vector`.
    T : jnp.ndarray [nz]
        Temperature, K.

    Returns
    -------
    jnp.ndarray [nr + 1, nz]
        K_eq in (cm^3)^dn, dn the reactant count minus the product count, in the forward slots that have a reverse.
    """
    nz = gibbs_sp.shape[1]
    g_pad = jnp.concatenate([gibbs_sp, jnp.zeros((1, nz))], axis=0)  # (ni+1, nz)
    r_idx = jnp.asarray(np.asarray(net.reactant_idx))  # (nr+1, S)
    p_idx = jnp.asarray(np.asarray(net.product_idx))
    r_st = jnp.asarray(np.asarray(net.reactant_stoich, dtype=np.float64))
    p_st = jnp.asarray(np.asarray(net.product_stoich, dtype=np.float64))

    reac = jnp.einsum("rs,rsz->rz", r_st, g_pad[r_idx])  # (nr+1, nz)
    prod = jnp.einsum("rs,rsz->rz", p_st, g_pad[p_idx])
    delta_n = (r_st.sum(axis=1) - p_st.sum(axis=1))[:, None]  # (nr+1, 1)
    Tg = jnp.asarray(T)[None, :]
    # Overflow guard; see _EXP_ARG_MAX.
    K_raw = jnp.exp(jnp.minimum(reac - prod, _EXP_ARG_MAX)) * (CORR * Tg) ** delta_n

    # Valid forward slots get a real K; everything else stays 1 (sentinel).
    nr = net.nr
    idx = np.arange(nr + 1)
    valid = net.is_forward & (idx + 1 < net.stop_rev_indx) & ~net.is_photo & ~net.is_ion & ~net.is_conden
    valid_m = jnp.asarray(np.asarray(valid, dtype=bool))[:, None]
    return jnp.where(valid_m, K_raw, 1.0)


def fill_reverse_k(net: Network, k_fwd: jnp.ndarray, K_eq: jnp.ndarray) -> jnp.ndarray:
    """Fill even (reverse) slots from forward rates / K_eq.

    Reverse slots beyond `stop_rev_indx` stay as they come in (zero out of
    :func:`compute_forward_k`): photo/conden/ion/radiative have no thermal
    reverse. Their forward slots are left untouched.

    Parameters
    ----------
    net : Network
        The parsed network.
    k_fwd : jnp.ndarray [nr + 1, nz]
        Forward rate constants, units as `build_rate_array`.
    K_eq : jnp.ndarray [nr + 1, nz]
        Equilibrium constants, from `K_eq_array`.

    Returns
    -------
    jnp.ndarray [nr + 1, nz]
        `k_fwd` with the reverse slots below `stop_rev_indx` filled.
    """
    nr = net.nr
    idx = np.arange(nr + 1)
    even_rev = (idx % 2 == 0) & (idx >= 2) & (idx < net.stop_rev_indx)
    partner = np.where(even_rev, idx - 1, 0)  # forward partner index
    even_rev_m = jnp.asarray(even_rev)[:, None]
    partner_j = jnp.asarray(partner)

    k_partner = k_fwd[partner_j]  # (nr+1, nz)
    K_partner = K_eq[partner_j]
    # K underflows to 0 only below about 80 K (notes "Known bugs, all repos"), where k_fwd / K has no finite value:
    # NaN makes the column fail loudly, as master's division does (op.py:304), and `setup_var_k` refuses it.
    k_rev = jnp.where(K_partner > 0, k_partner / jnp.where(K_partner > 0, K_partner, 1.0), jnp.nan)
    return jnp.where(even_rev_m, k_rev, k_fwd)


# cm3 s^-1: the collision limit of apply_collision_limit (notes "Parity ledger"). A ceiling at the gas-kinetic
# collision rate constant, not a measured rate; fixed, and repeated by the oracle copy's patch in tests/oracle.py.
K_COLL = 1e-9


def apply_collision_limit(net: Network, k: jnp.ndarray, M: jnp.ndarray) -> jnp.ndarray:
    """Scale each thermal forward / reverse pair by c = min(1, K_COLL / q) (notes "Parity ledger"; not in master).

    q is the larger of the two directions' bimolecular-equivalent rates, k M^(three-body) M^(m - 2) with m the slot's
    reactant molecules (stoichiometry, M excluded). M counts as a collision partner, so a direction counts when
    m + three-body >= 2: for a dissociation A + M, q is k itself, and a low-pressure dissociation rate constant cannot
    exceed the collision rate constant. A first-order slot (one molecule, no M) does not count. Both directions take
    the same c, so their ratio (K_eq) and the equilibrium are unchanged. Method: docs/method.md "Network files".

    Parameters
    ----------
    net : Network
        The parsed network.
    k : jnp.ndarray [nr + 1, nz]
        Rate constants with the reverse slots filled, cm^(3(m-1)) s^-1 for a row of m density factors (M included).
    M : jnp.ndarray [nz]
        Total number density, cm^-3.

    Returns
    -------
    jnp.ndarray [nr + 1, nz]
        `k` with each super-collisional thermal pair scaled down.
    """
    m = np.asarray(net.reactant_stoich).sum(axis=1)
    three_body = np.asarray(net.is_three_body, float)
    expo = three_body + m - 2.0  # power of M in q
    idx = np.arange(net.nr + 1)
    fwd = (idx % 2 == 1) & (idx + 1 < net.stop_rev_indx)  # forward slots with a thermal reverse
    elig = jnp.asarray(m + three_body >= 2)[:, None]
    q = k * M[None, :] ** jnp.asarray(expo)[:, None]
    r = jnp.where(elig, q / K_COLL, 0.0)
    fi = np.flatnonzero(fwd)
    rp = jnp.maximum(r[fi], r[fi + 1])  # the pair's larger ratio
    c = 1.0 / jnp.maximum(rp, 1.0)
    scale = jnp.ones_like(k).at[fi].set(c).at[fi + 1].set(c)
    return k * scale


def apply_remove_list(net: Network, k: _ArrayT, remove_list: Iterable[int] | None) -> _ArrayT:
    """Zero the rows in `remove_list`.

    No auto-pairing: passing a lone forward leaves its reverse intact.

    Accepts a NumPy or a JAX `k` and returns the same kind, so the on-graph
    build and the host post-photolysis pass share one implementation.

    Parameters
    ----------
    net : Network
        The parsed network.
    k : np.ndarray or jnp.ndarray [nr + 1, nz]
        Rate constants, units as `build_rate_array`.
    remove_list : iterable of int or None
        Rows to zero, reaction ids in 1..nr.

    Returns
    -------
    np.ndarray or jnp.ndarray [nr + 1, nz]
        `k` with those rows zero, the same kind as `k`.

    Raises
    ------
    ValueError
        If an id is outside 1..nr.
    """
    if not remove_list:
        return k
    ids = [int(i) for i in remove_list]
    bad = [i for i in ids if not 1 <= i <= net.nr]
    if bad:
        raise ValueError(f"remove_list ids {bad} are not reactions of this network: give ids in [1, {net.nr}].")
    rm = np.zeros(net.nr + 1, dtype=bool)
    rm[ids] = True
    if isinstance(k, np.ndarray):
        return np.where(rm[:, None], 0.0, k)
    return jnp.where(jnp.asarray(rm)[:, None], 0.0, k)


def build_rate_array(
    net: Network,
    T: jnp.ndarray,
    M: jnp.ndarray,
    nasa9_coeffs: np.ndarray,
    remove_list: Iterable[int] | None = None,
    use_lowT_caps: bool = False,
    rate_coeffs: dict | None = None,
) -> jnp.ndarray:
    """End-to-end: forward(T) -> (lowT caps) -> reverse via Gibbs(T) -> remove -> collision limit.

    Parameters
    ----------
    net : Network
        The parsed network.
    T : jnp.ndarray [nz]
        Temperature, K.
    M : jnp.ndarray [nz]
        Total number density, cm^-3.
    nasa9_coeffs : np.ndarray [ni, 2, 10]
        NASA-9 thermo table; differentiable, it flows through the Gibbs reverse path.
    remove_list : iterable of int or None, optional
        Rows to zero, after the reverse fill and before the collision limit (no forward/reverse pairing).
    use_lowT_caps : bool, optional
        Apply the low-T caps, to match `cfg.use_lowT_limit_rates` on cool networks (off by default -- the hot
        benchmarks never trigger the caps).
    rate_coeffs : dict or None, optional
        Any of `a/n/E/a_inf/n_inf/E_inf` as [nr + 1] JAX arrays, to differentiate w.r.t. Arrhenius
        rate-coefficient uncertainty; None takes the network's values.

    Returns
    -------
    jnp.ndarray [nr + 1, nz]
        Rate constants, cm^(3(m-1)) s^-1 for a row of m density factors (M included). Row 0 is unused (1-based
        reactions); reverse slots beyond `net.stop_rev_indx` and photo, ion and conden slots are zero.
    """
    k_fwd = compute_forward_k(net, T, M, **(rate_coeffs or {}))
    if use_lowT_caps:
        k_fwd = apply_lowT_caps(net, k_fwd, T, M)
    g_sp = gibbs_sp_vector(nasa9_coeffs, T)
    K_eq = K_eq_array(net, g_sp, T)
    # `remove_list` is applied in its own pass, after the reverse fill, to
    # match master (no auto fwd/rev pairing), and before the collision limit,
    # so a removed slot does not scale its partner.
    k = fill_reverse_k(net, k_fwd, K_eq)
    k = apply_remove_list(net, k, remove_list)
    return apply_collision_limit(net, k, M)


def _assert_reversible_thermo_present(net: Network, present: np.ndarray) -> None:
    """Raise if a species in a reversible reaction lacks NASA-9 thermo.

    `load_nasa9` leaves a missing species' coefficients zero, which corrupts
    `K_eq` and every reverse rate it enters. Master also raises
    `FileNotFoundError`: its generated chem_funs.py:2985 loads NASA-9 for every
    species at import, before `remove_list` is read (op.py:300, :314). Only
    species in a reaction below `stop_rev_indx` need thermo; condensate-,
    photo- and ion-only species may have no NASA-9 file.
    """
    needed: set[int] = set()
    last_rev = min(net.stop_rev_indx, net.nr + 1)
    for i in range(1, last_rev):
        for idx_arr, st_arr in (
            (net.reactant_idx, net.reactant_stoich),
            (net.product_idx, net.product_stoich),
        ):
            for slot in range(idx_arr.shape[1]):
                if st_arr[i, slot] == 0.0:
                    continue
                sp = int(idx_arr[i, slot])
                if 0 <= sp < net.ni:
                    needed.add(sp)
    missing = [net.species[j] for j in sorted(needed) if not bool(present[j])]
    if missing:
        raise FileNotFoundError(
            "Missing NASA-9 thermo file(s) for species used in reversible "
            f"reactions: {', '.join(missing)}. Each needs thermo/NASA9/<sp>.txt "
            "(a missing file silently zeros its Gibbs energy and corrupts the "
            "reverse rates). Add the file or delete the reactions from the "
            "network file; remove_list cannot help, the check runs before it."
        )


def setup_var_k(cfg: Config, var: types.SimpleNamespace, atm: types.SimpleNamespace) -> Network:
    """Load NASA-9 coeffs for the import-locked network and freeze `var.k_arr`.

    The host half of the setup contract: it resolves the files and pins the
    result to NumPy for the runner. The physics is :func:`build_rate_array`,
    the same call a temperature gradient makes. `np.array` (not `asarray`):
    `op_jax.compute_J` writes the photolysis rows into `var.k_arr` in place,
    and a view of a JAX buffer is read-only.

    Parameters
    ----------
    cfg : Config
        The run's config: `network`, `remove_list`, `use_lowT_limit_rates`.
    var : types.SimpleNamespace
        Legacy state container; receives `k_arr` ([nr + 1, nz] np.ndarray).
    atm : types.SimpleNamespace
        Legacy atmosphere container: `Tco` (K) and `M` (cm^-3).

    Returns
    -------
    Network
        The import-locked network.

    Raises
    ------
    ValueError
        If a reverse rate has no finite value because its K_eq underflows (a column below about 80 K).
    """
    from . import chem_funs
    from .state import _assert_frozen_knobs_match_import

    _assert_frozen_knobs_match_import(cfg)
    network = chem_funs.NETWORK

    nasa9_coeffs, present = load_nasa9(network.species, thermo_dir(cfg.network))
    _assert_reversible_thermo_present(network, present)
    var.k_arr = np.array(
        build_rate_array(
            network,
            jnp.asarray(np.asarray(atm.Tco, dtype=np.float64)),
            jnp.asarray(np.asarray(atm.M, dtype=np.float64)),
            nasa9_coeffs,
            remove_list=cfg.remove_list,
            use_lowT_caps=bool(cfg.use_lowT_limit_rates),
        ),
        dtype=np.float64,
    )
    bad = np.argwhere(np.isnan(var.k_arr))
    if bad.size:
        i, z = bad[0]
        raise ValueError(
            f"{len(bad)} reverse rate(s) have no finite value: K_eq underflows to 0 at T = {float(atm.Tco[z]):.1f} K "
            f"(first: row {int(i)}, layer {int(z)}). The NASA-9 Gibbs energies give this only below about 80 K; "
            "raise the column's coldest temperature."
        )
    return network


def apply_photo_remove(cfg: Config, var: types.SimpleNamespace, network: Network) -> None:
    """Re-apply `cfg.remove_list` after the photolysis rows of `var.k_arr` were overwritten.

    `compute_J` and `compute_Jion` write those rows.

    Parameters
    ----------
    cfg : Config
        The run's config: `remove_list`.
    var : types.SimpleNamespace
        Legacy state container; `k_arr` is replaced.
    network : Network
        The import-locked network.
    """
    var.k_arr = np.array(apply_remove_list(network, var.k_arr, cfg.remove_list), dtype=np.float64)
