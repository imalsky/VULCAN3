"""Pure-JAX atmosphere-refresh kernels: mu/dz/g/Hp + diffusion-limited escape.

The hydrostatic loop is a true sequential dependency
(`zco[i+1] = zco[i] + dz[i]`) and uses two `lax.scan`s: one upward from
`pref_indx` and one downward to 0; the downward scan is length-0 when
`pref_indx == 0`.

Units: CGS throughout: T in K, pressure in dyn cm^-2, number density in cm^-3, length in cm, time in s.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .phy_const import UNDERFLOW_DENOM

__all__ = ["AtmRefreshStatic", "hydrostatic_step", "recompute_vm_jax", "update_mu_dz_jax", "update_phi_esc_jax"]


def hydrostatic_step(
    T: jnp.ndarray, mu: jnp.ndarray, g: jnp.ndarray, p_lo: jnp.ndarray, p_hi: jnp.ndarray, kb: float, Navo: float
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pressure scale height `Hp` and layer thickness `dz` for one layer.

    The single definition of the formula: `_transport_setup._scan_up_mu_dz_g` and
    `_scan_down_mu_dz_g` call it too. It lives here because `atm_setup`
    imports `atm_refresh`, not the other way round. `UNDERFLOW_DENOM` binds
    only when `mu*g` underflows to zero (a layer with no gas), so it is a
    no-op on any physical column.

    Parameters
    ----------
    T : jnp.ndarray []
        Layer temperature, K.
    mu : jnp.ndarray []
        Mean molar mass, g/mol.
    g : jnp.ndarray []
        Gravity, cm/s^2.
    p_lo : jnp.ndarray []
        Pressure at the layer's lower interface, dyne/cm^2.
    p_hi : jnp.ndarray []
        Pressure at the layer's upper interface, dyne/cm^2.
    kb : float
        Boltzmann constant, erg/K.
    Navo : float
        Avogadro constant, mol^-1.

    Returns
    -------
    Hp : jnp.ndarray []
        Pressure scale height, cm.
    dz : jnp.ndarray []
        Layer thickness, cm.
    """
    denom = jnp.maximum(mu / Navo * g, UNDERFLOW_DENOM)
    Hp = kb * T / denom
    return Hp, Hp * jnp.log(p_lo / p_hi)


class AtmRefreshStatic(NamedTuple):
    """Closed-over static inputs to the atm-refresh kernels."""

    Tco: jnp.ndarray  # (nz,) layer-center temperature (K)
    pico: jnp.ndarray  # (nz+1,) interface pressure (dyne/cm^2)
    ms: jnp.ndarray  # (ni,) molar mass per species (g/mol; /Navo in formulas)
    Dzz_top: jnp.ndarray  # (ni,) molecular diffusion at the top interface
    diff_esc_idx: jnp.ndarray  # (n_esc,) int32, species indices for diffusion-limited escape
    pref_indx: int  # static, reference layer index (zco==zco_pref here)
    zco_pref: float | jnp.ndarray  # z at the reference layer (0.0 for gas giants)
    gs: float | jnp.ndarray  # surface gravity at zco_pref (cm/s^2)
    Rp: float | jnp.ndarray  # planetary radius (cm)
    kb: float
    Navo: float
    max_flux: float  # floor on the escape flux: top_flux >= -max_flux (cfg.max_flux)
    nz: int  # static


def update_mu_dz_jax(
    ymix: jnp.ndarray, st: AtmRefreshStatic
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Recompute the hydrostatic geometry from the current composition.

    `Ti` is intentionally not returned: it depends only on the
    static `Tco` and is captured once at OuterLoop init.

    Parameters
    ----------
    ymix : jnp.ndarray [nz, ni]
        Mixing ratios.
    st : AtmRefreshStatic
        The static column inputs.

    Returns
    -------
    mu : jnp.ndarray [nz]
        Mean molar mass, g/mol.
    g : jnp.ndarray [nz]
        Gravity, cm/s^2.
    Hp : jnp.ndarray [nz]
        Pressure scale height, cm.
    dz : jnp.ndarray [nz]
        Layer thickness, cm.
    zco : jnp.ndarray [nz + 1]
        Interface height, cm, `st.zco_pref` at `st.pref_indx`.
    dzi : jnp.ndarray [nz - 1]
        Spacing of layer centres across each interior interface, cm.
    Hpi : jnp.ndarray [nz - 1]
        Interior-interface scale height, cm.
    """
    Tco = st.Tco
    pico = st.pico
    pref_indx = st.pref_indx
    gs = st.gs
    Rp = st.Rp
    kb = st.kb
    Navo = st.Navo
    nz = st.nz
    zco_pref = jnp.float64(st.zco_pref)

    mu = jnp.einsum("zi,i->z", ymix, st.ms)

    # Forward scan upward from `pref_indx` to nz-1.
    def fwd_step(
        zco_i: jnp.ndarray, i: jnp.ndarray
    ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        # g at the reference layer is gs by definition; above it, g follows
        # the inverse-square law from Rp+zco[i].
        is_pref = i == pref_indx
        g_i = jnp.where(is_pref, gs, gs * (Rp / (Rp + zco_i)) ** 2)
        Hp_i, dz_i = hydrostatic_step(Tco[i], mu[i], g_i, pico[i], pico[i + 1], kb, Navo)
        zco_ip1 = zco_i + dz_i
        return zco_ip1, (g_i, Hp_i, dz_i, zco_ip1)

    fwd_indices = jnp.arange(pref_indx, nz, dtype=jnp.int32)
    _, (g_fwd, Hp_fwd, dz_fwd, zco_above) = jax.lax.scan(
        fwd_step,
        zco_pref,
        fwd_indices,
    )

    # Backward scan downward from pref_indx-1 to 0; length 0 when pref_indx==0.
    def bwd_step(
        zco_ip1: jnp.ndarray, i: jnp.ndarray
    ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        # The layer sits below zco[i+1], so g uses Rp+zco[i+1].
        g_i = gs * (Rp / (Rp + zco_ip1)) ** 2
        Hp_i, dz_i = hydrostatic_step(Tco[i], mu[i], g_i, pico[i], pico[i + 1], kb, Navo)
        zco_i = zco_ip1 - dz_i
        return zco_i, (g_i, Hp_i, dz_i, zco_i)

    # `reverse=True` walks i from pref_indx-1 down to 0 and stacks each output
    # at its own index, so the results come out in canonical 0..pref_indx-1
    # order with no flips.
    bwd_indices = jnp.arange(0, pref_indx, dtype=jnp.int32)
    _, (g_bwd, Hp_bwd, dz_bwd, zco_below) = jax.lax.scan(
        bwd_step,
        zco_pref,
        bwd_indices,
        reverse=True,
    )

    g = jnp.concatenate([g_bwd, g_fwd])
    Hp = jnp.concatenate([Hp_bwd, Hp_fwd])
    dz = jnp.concatenate([dz_bwd, dz_fwd])
    zco = jnp.concatenate([zco_below, zco_pref[None], zco_above])

    dzi = 0.5 * (dz[:-1] + dz[1:])
    Hpi = 0.5 * (Hp[:-1] + Hp[1:])

    return mu, g, Hp, dz, zco, dzi, Hpi


def recompute_vm_jax(
    g: jnp.ndarray,
    Hpi: jnp.ndarray,
    dzi: jnp.ndarray,
    Dzz: jnp.ndarray,
    ms: jnp.ndarray,
    alpha: jnp.ndarray,
    Tco: jnp.ndarray,
    kb: float,
    Navo: float,
) -> jnp.ndarray:
    """Recompute the interface molecular-diffusion drift velocity `vm`.

    `vm` depends on composition (through `Hpi`) and on `g`, so it is refreshed
    with the geometry every `update_frq` steps, as `op.update_mu_dz` does
    (vm_branch). The frozen `Dzz`, `ms`, `alpha` and `Tco` come from
    `AtmStatic`; `g`/`Hpi`/`dzi` are the refreshed geometry from the carry.
    Formula as `atm_setup.compute_mol_diff`.

    Parameters
    ----------
    g : jnp.ndarray [nz]
        Gravity, cm/s^2.
    Hpi : jnp.ndarray [nz - 1]
        Interior-interface scale height, cm.
    dzi : jnp.ndarray [nz - 1]
        Spacing of layer centres across each interior interface, cm.
    Dzz : jnp.ndarray [nz - 1, ni]
        Molecular diffusion coefficient at the interior interfaces, cm^2/s.
    ms : jnp.ndarray [ni]
        Molar mass per species, g/mol.
    alpha : jnp.ndarray [ni]
        Thermal-diffusion factor per species.
    Tco : jnp.ndarray [nz]
        Layer temperature, K.
    kb : float
        Boltzmann constant, erg/K.
    Navo : float
        Avogadro constant, mol^-1.

    Returns
    -------
    jnp.ndarray [nz - 1, ni]
        Drift velocity at the interior interfaces, cm/s.
    """
    Ti = 0.5 * (Tco[:-1] + Tco[1:])  # (nz-1,)
    delta_Ti = Tco[1:] - Tco[:-1]  # (nz-1,)
    inv_Hi = ms[None, :] * g[:, None] / (Navo * kb * Tco[:, None])  # (nz, ni)
    H_cell = 1.0 / inv_Hi
    Hi_interf = 1.0 / (0.5 * (H_cell[:-1] + H_cell[1:]))  # (nz-1, ni)
    drift = Hi_interf - 1.0 / Hpi[:, None] + alpha[None, :] / Ti[:, None] * delta_Ti[:, None] / dzi[:, None]
    return -Dzz * drift  # (nz-1, ni)


def update_phi_esc_jax(
    y: jnp.ndarray,
    g: jnp.ndarray,
    Hp: jnp.ndarray,
    top_flux_in: jnp.ndarray,
    st: AtmRefreshStatic,
) -> jnp.ndarray:
    """Diffusion-limited escape flux at TOA for each species in `diff_esc_idx`, in [-max_flux, 0].

    Other species pass through unchanged.

    Parameters
    ----------
    y : jnp.ndarray [nz, ni]
        Number densities, cm^-3.
    g : jnp.ndarray [nz]
        Gravity, cm/s^2; only the top layer is read.
    Hp : jnp.ndarray [nz]
        Pressure scale height, cm; only the top layer is read.
    top_flux_in : jnp.ndarray [ni]
        Top boundary flux, cm^-2 s^-1.
    st : AtmRefreshStatic
        The static column inputs: `diff_esc_idx`, `Dzz_top`, `max_flux`.

    Returns
    -------
    jnp.ndarray [ni]
        Top boundary flux, cm^-2 s^-1 (negative escapes), with the escape species overwritten.
    """
    diff_esc_idx = st.diff_esc_idx
    Tco_top = st.Tco[-1]
    kb = st.kb
    Navo = st.Navo
    max_flux = st.max_flux

    y_esc = y[-1, diff_esc_idx]
    Dzz_esc = st.Dzz_top[diff_esc_idx]
    ms_esc = st.ms[diff_esc_idx]
    g_top = g[-1]
    Hp_top = Hp[-1]

    flux = -Dzz_esc * y_esc * (1.0 / Hp_top - ms_esc * g_top / (Navo * kb * Tco_top))
    # Outward only: escape never feeds the top layer, also for a species heavier than the mean gas there.
    flux = jnp.clip(flux, -max_flux, 0.0)

    return top_flux_in.at[diff_esc_idx].set(flux)
