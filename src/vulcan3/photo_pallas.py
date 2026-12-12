"""The photolysis column on a CUDA GPU: optical depth, direct beam and both two-stream sweeps in one Pallas kernel.

`make_two_stream_column` returns what `photo.compute_tau_jax` and `photo.compute_flux_jax` give the photolysis branch.
One Triton program per block of bins walks the layers in order: top down for the depth, the direct beam and the down
sweep, bottom up for the up sweep and the actinic flux. The XLA pair sums the depth with a cumsum and runs the sweeps
as associative scans, and the kernel multiplies by reciprocals where the pair divides, so the two agree to roundoff,
not bitwise. The tangent is the XLA pair's (`custom_jvp`). Taken under `VULCAN3_SOLVER=ffi` on a CUDA device
(`_loop_branches._make_photo_branch`); notes "Efficiency program".
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp

from . import photo as _photo
from .phy_const import UNDERFLOW_DENOM

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._carry import _PhotoStatic

__all__ = ["make_two_stream_column"]

# Bins per Triton program and warps per program: the fastest of 16, 32 and 64 bins at 1 or 2 warps for this kernel
# on an RTX 6000 Ada (128 W39b columns, per photolysis call: 32 bins 1 warp 36.3 ms, 64 bins 37.1 ms, 16 bins 46.6 ms).
_BINS_PER_PROGRAM = 32
_NUM_WARPS = 1

Column = tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]
Carry = tuple[jnp.ndarray, ...]


def _column_terms(
    y: jnp.ndarray, dz: jnp.ndarray, ymix: jnp.ndarray, pd: _photo.PhotoData
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return the layer depths and the albedo's two cross-section sums, (nz, nbin) each.

    Written as `compute_tau_jax` (before its cumsum) and `compute_flux_jax` write them, which stay the CPU program;
    `tests/test_photo_pallas.py` holds the two forms together.
    """
    nz = y.shape[0]
    nbin = pd.absp_cross.shape[1]
    zeros = jnp.zeros((nz, nbin))
    abs_layer = (
        jnp.einsum("js,sb->jb", y[:, pd.absp_idx], pd.absp_cross) * dz[:, None] if pd.absp_idx.shape[0] else zeros
    )
    tot_abs = jnp.einsum("js,sb->jb", ymix[:, pd.absp_idx], pd.absp_cross) if pd.absp_idx.shape[0] else zeros
    if pd.absp_T_idx.shape[0] > 0:
        cross_T = pd.absp_T_cross.transpose(1, 0, 2)
        abs_layer = abs_layer + jnp.sum(y[:, pd.absp_T_idx][:, :, None] * cross_T, axis=1) * dz[:, None]
        tot_abs = tot_abs + jnp.sum(ymix[:, pd.absp_T_idx][:, :, None] * cross_T, axis=1)
    tot_scat = zeros
    if pd.scat_idx.shape[0] > 0:
        abs_layer = abs_layer + jnp.einsum("js,sb->jb", y[:, pd.scat_idx], pd.scat_cross) * dz[:, None]
        tot_scat = jnp.einsum("js,sb->jb", ymix[:, pd.scat_idx], pd.scat_cross)
    return abs_layer, tot_abs, tot_scat


def _kernel_column(
    abs_layer: jnp.ndarray,
    tot_abs: jnp.ndarray,
    tot_scat: jnp.ndarray,
    dflux_u_prev: jnp.ndarray,
    sflux_top: jnp.ndarray,
    bins: jnp.ndarray,
    mu_zenith: float,
    edd: float,
    hc: float,
) -> Column:
    """Run the column kernel; return `(tau, aflux, sflux, dflux_u)` as `compute_flux_jax` defines them."""
    from jax.experimental import pallas as pl  # GPU only: Pallas and Triton load with the first kernel
    from jax.experimental.pallas import triton as plt

    nz, nbin = tot_abs.shape
    width = _BINS_PER_PROGRAM
    mu_ang = -1.0 * mu_zenith
    inv_mu = 1.0 / mu_ang  # XLA turns the pair's `x / mu_ang` into `x * (1 / mu_ang)`
    f64 = jnp.float64

    def kernel(*refs: Any) -> None:  # Pallas refs have no public type
        abs_ref, ta_ref, ts_ref, dup_ref, stop_ref, bins_ref = refs[:6]
        tau_ref, sf_ref, af_ref, du_ref, a_ref, bu_ref, dd_ref = refs[6:]
        first = pl.program_id(0) * width
        cols = pl.ds(first, width)
        mask = first + jnp.arange(width) < nbin

        def ld(ref: Any, z: int | jnp.ndarray) -> jnp.ndarray:
            return pl.load(ref, (z, cols), mask=mask, other=1.0)  # 1.0 keeps the padding bins finite

        def st(ref: Any, z: int | jnp.ndarray, v: jnp.ndarray) -> None:
            pl.store(ref, (z, cols), v, mask=mask)

        stop = pl.load(stop_ref, (cols,), mask=mask, other=1.0)
        wavelength = pl.load(bins_ref, (cols,), mask=mask, other=1.0)
        zero = jnp.zeros((width,), f64)
        sf_top = stop * jnp.exp(zero * inv_mu)
        st(tau_ref, nz, zero)
        st(sf_ref, nz, sf_top)
        st(dd_ref, nz, zero)

        def down(i: jnp.ndarray, carry: Carry) -> Carry:
            # top down: depth, beam, coefficients, dflux_d, and the up sweep's slope and offset
            t1, s1, d_above = carry
            z = nz - 1 - i
            t0 = t1 + ld(abs_ref, z)
            s0 = stop * jnp.exp(t0 * inv_mu)
            st(tau_ref, z, t0)
            st(sf_ref, z, s0)
            dir0 = s0 * (-mu_ang)
            dir1 = s1 * (-mu_ang)
            delta_tau = t0 - t1
            ta, ts = ld(ta_ref, z), ld(ts_ref, z)
            w0 = ts / jnp.maximum(ta + ts, UNDERFLOW_DENOM)
            w0 = jnp.where(jnp.isnan(w0), 0.0, w0)
            w0 = jnp.minimum(w0, _photo._W0_MAX)
            sq = jnp.sqrt(1.0 - w0)
            tran = jnp.exp(-1.0 / edd * sq * delta_tau)
            tran2 = tran * tran
            zeta_p = 0.5 * (1.0 + sq)
            zeta_m = 0.5 * (1.0 - sq)
            ll = -1.0 * w0 / (1.0 / (mu_ang * mu_ang) - 1.0 / (edd * edd) * (1.0 - w0))
            g_p = 0.5 * (ll * (1.0 / edd + 1.0 / mu_ang))
            g_m = 0.5 * (ll * (1.0 / edd - 1.0 / mu_ang))
            chi = zeta_m * zeta_m * tran2 - zeta_p * zeta_p
            chi = jnp.where(chi > -UNDERFLOW_DENOM, -UNDERFLOW_DENOM, chi)
            xi = zeta_p * zeta_m * (1.0 - tran2)
            phi = (zeta_m * zeta_m - zeta_p * zeta_p) * tran
            i_u = phi * g_p * dir0 - (xi * g_m + chi * g_p) * dir1
            i_d = phi * g_m * dir1 - (chi * g_m + xi * g_p) * dir0
            inv_chi = 1.0 / chi  # one divide for three, as `to_photons` below: FP64 divides are slow
            a = phi * inv_chi
            d0 = a * d_above + (-xi * ld(dup_ref, z) + i_d * inv_mu) * inv_chi
            st(a_ref, z, a)
            st(bu_ref, z, (-xi * d_above + i_u * inv_mu) * inv_chi)  # the up sweep's offset reads dflux_d[z + 1]
            st(dd_ref, z, d0)
            return t0, s0, d0

        jax.lax.fori_loop(0, nz, down, (zero, sf_top, zero))
        st(du_ref, 0, zero)
        to_photons = wavelength * (1.0 / hc)

        def up(z: jnp.ndarray, carry: Carry) -> Carry:  # bottom up: dflux_u, aflux
            u0, d0, s0 = carry
            u1 = ld(a_ref, z) * u0 + ld(bu_ref, z)
            d1, s1 = ld(dd_ref, z + 1), ld(sf_ref, z + 1)
            st(du_ref, z + 1, u1)
            st(af_ref, z, (0.5 * (s0 + s1) + (0.5 / edd) * (u0 + u1 + d1 + d0)) * to_photons)
            return u1, d1, s1

        jax.lax.fori_loop(0, nz, up, (zero, ld(dd_ref, 0), ld(sf_ref, 0)))

    edges = jax.ShapeDtypeStruct((nz + 1, nbin), f64)
    layers = jax.ShapeDtypeStruct((nz, nbin), f64)
    # Outputs tau, sflux, aflux, dflux_u, then the kernel's scratch: the sweep's slope and offset, and dflux_d.
    tau, sflux, aflux, dflux_u, *_ = pl.pallas_call(
        kernel,
        out_shape=(edges, edges, layers, edges, layers, layers, edges),
        grid=(pl.cdiv(nbin, width),),
        compiler_params=plt.CompilerParams(num_warps=_NUM_WARPS, num_stages=1),
    )(abs_layer, tot_abs, tot_scat, dflux_u_prev, sflux_top, bins)
    return tau, aflux, sflux, dflux_u


def make_two_stream_column(photo_static: _PhotoStatic) -> Callable[..., Column]:
    """Build the kernel form of the photolysis branch's depth and flux.

    Parameters
    ----------
    photo_static : _PhotoStatic
        The runner's photolysis constants. Isotropic scattering only.

    Returns
    -------
    Callable
        ``column(y, dz, ymix, absp_T_cross, dflux_u_prev) -> (tau, aflux, sflux, dflux_u)``, with ``y`` [nz, ni] in
        cm^-3, ``dz`` [nz] in cm, ``ymix`` [nz, ni], ``absp_T_cross`` [n_absp_T, nz, nbin] in cm^2 and
        ``dflux_u_prev`` [nz + 1, nbin], as `photo.compute_tau_jax` and `photo.compute_flux_jax` take and return
        them. Its tangent is theirs.

    Raises
    ------
    ValueError
        If `ag0` is not zero: the kernel has only the isotropic coefficients.
    """
    ps = photo_static
    if not ps.ag0_is_zero:
        raise ValueError(
            f"the GPU photolysis kernel takes isotropic scattering only (ag0 = {ps.ag0}); run with VULCAN3_SOLVER=fast"
        )
    mu_zenith, edd, hc = float(ps.mu_zenith), float(ps.edd), float(ps.hc)

    def xla_column(
        y: jnp.ndarray, dz: jnp.ndarray, ymix: jnp.ndarray, absp_T_cross: jnp.ndarray, dflux_u_prev: jnp.ndarray
    ) -> Column:
        pd = ps.photo_data._replace(absp_T_cross=absp_T_cross)
        tau = _photo.compute_tau_jax(y, dz, pd)
        aflux, sflux, _, dflux_u = _photo.compute_flux_jax(
            tau, ps.sflux_top, ymix, pd, ps.bins, ps.mu_zenith, ps.edd, ps.ag0, ps.hc, dflux_u_prev, ag0_is_zero=True
        )
        return tau, aflux, sflux, dflux_u

    @jax.custom_jvp
    def column(
        y: jnp.ndarray, dz: jnp.ndarray, ymix: jnp.ndarray, absp_T_cross: jnp.ndarray, dflux_u_prev: jnp.ndarray
    ) -> Column:
        terms = _column_terms(y, dz, ymix, ps.photo_data._replace(absp_T_cross=absp_T_cross))
        return _kernel_column(*terms, dflux_u_prev, ps.sflux_top, ps.bins, mu_zenith, edd, hc)

    @column.defjvp
    def _column_jvp(primals: tuple[jnp.ndarray, ...], tangents: tuple[jnp.ndarray, ...]) -> tuple[Column, Column]:
        _, tangents_out = jax.jvp(xla_column, primals, tangents)
        return column(*primals), tangents_out

    return column
