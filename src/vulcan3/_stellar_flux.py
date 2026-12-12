"""Read the stellar flux onto the wavelength bins."""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from ._paths import resolve_data_path
from .phy_const import au, r_sun

if TYPE_CHECKING:
    from .config import Config

__all__ = ["read_sflux_binned"]

logger = logging.getLogger(__name__)


def read_sflux_binned(
    cfg: Config,
    bins: np.ndarray,
    sflux_raw: np.ndarray | None = None,
) -> dict[str, np.ndarray | int | float]:
    """Interpolate the stellar flux onto VULCAN's uniform photo bins grid.

    The flux is scaled from the stellar surface to the orbit by `(r_star / orbit_radius)^2`; bins outside the file
    are zero-filled, with a RuntimeWarning.

    Parameters
    ----------
    cfg : Config
        The run's config: `sflux_file`, `r_star`, `orbit_radius`, `dbin1`, `dbin2`, `dbin_12trans`.
    bins : np.ndarray [nbin]
        Wavelength bin centres, nm.
    sflux_raw : np.ndarray or None, optional
        Structured array with fields `lambda` (nm) and `flux` (erg cm^-2 s^-1 nm^-1 at the stellar surface), in
        place of reading `cfg.sflux_file`; for tests.

    Returns
    -------
    dict
        `sflux_top` (np.ndarray [nbin], erg cm^-2 s^-1 nm^-1 at the top of the atmosphere) and `sflux_din12_indx`
        (int, the index of the `dbin_12trans` node in `bins`).

    Raises
    ------
    ValueError
        If the flux columns are malformed, non-finite, negative or not sorted, no bin lies inside the file's
        wavelength range, or `bins` lacks one internal `dbin_12trans` node.
    """
    if sflux_raw is None:
        sflux_raw = np.genfromtxt(
            resolve_data_path(cfg.sflux_file),
            dtype=float,
            skip_header=1,
            names=["lambda", "flux"],
        )
    bins_np = np.asarray(bins, dtype=np.float64)
    dbin1 = float(cfg.dbin1)
    dbin2 = float(cfg.dbin2)
    dbin_12 = float(cfg.dbin_12trans)
    raw_lambda = np.asarray(sflux_raw["lambda"], dtype=np.float64)
    # Scale the surface flux to the planet's orbit by (R_star / r_orbit)^2.
    geom = (float(cfg.r_star) * r_sun / (au * float(cfg.orbit_radius))) ** 2
    raw_flux = np.asarray(sflux_raw["flux"], dtype=np.float64) * geom
    # np.interp needs non-decreasing wavelengths; duplicates are allowed
    # (sflux-epseri.txt has 20).
    # bin_min comes from wavelength[0], as upstream (op.py:575).
    if (
        raw_lambda.ndim != 1
        or raw_lambda.shape != raw_flux.shape
        or raw_lambda.size < 2
        or not (np.all(np.isfinite(raw_lambda)) and np.all(np.isfinite(raw_flux)))
    ):
        raise ValueError(
            f"stellar flux {cfg.sflux_file}: need equal-length finite 1-D wavelength/flux "
            f"columns with >= 2 rows (got shapes {raw_lambda.shape}, {raw_flux.shape})"
        )
    if np.any(raw_lambda <= 0.0) or np.any(np.diff(raw_lambda) < 0.0) or np.any(raw_flux < 0.0):
        raise ValueError(
            f"stellar flux {cfg.sflux_file}: wavelength must be positive and "
            f"non-decreasing and flux non-negative (min lambda {raw_lambda.min():g}, "
            f"min diff {np.diff(raw_lambda).min():g}, min flux {raw_flux.min():g})"
        )

    # With no bin inside the file the flux is zero everywhere, and the energy diagnostic below indexes past the table
    # (VULCAN 2's build_atm.py:641-649 does the same).
    if bins_np[0] >= raw_lambda[-1] or bins_np[-1] < raw_lambda[0]:
        raise ValueError(
            f"stellar flux {cfg.sflux_file} spans [{raw_lambda[0]:g}, {raw_lambda[-1]:g}] nm and the photolysis bins "
            f"span [{bins_np[0]:g}, {bins_np[-1]:g}] nm: they do not overlap, so there is no light to photolyse. "
            "Set photo_lambda_min and photo_lambda_max inside the file's range, or use another sflux_file."
        )
    # Bins and the star file are independent; warn when bins outside the file
    # are zero-filled.
    if bins_np[0] < raw_lambda[0] or bins_np[-1] > raw_lambda[-1]:
        warnings.warn(
            f"stellar flux {cfg.sflux_file} spans "
            f"[{raw_lambda[0]:g}, {raw_lambda[-1]:g}] nm but the photolysis bins "
            f"span [{bins_np[0]:g}, {bins_np[-1]:g}] nm; bins outside the file are "
            "zero-filled, so photolysis is switched off there.",
            RuntimeWarning,
            stacklevel=2,
        )

    sflux_top = np.asarray(
        jnp.interp(
            jnp.asarray(bins_np),
            jnp.asarray(raw_lambda),
            jnp.asarray(raw_flux),
            left=0.0,
            right=0.0,
        ),
        dtype=np.float64,
    )

    # Upstream (build_atm.py:635, :652) leaves sflux_din12_indx = -1 when the node is
    # absent and compute_J then integrates bins[:-1] at dbin1 (dropping the
    # last bin); refused here instead.
    transition = np.flatnonzero(bins_np == dbin_12)
    if transition.size != 1 or transition[0] == 0 or transition[0] == bins_np.size - 1:
        raise ValueError(
            f"photolysis grid must contain one internal dbin_12trans={dbin_12:g} nm node "
            f"(grid [{bins_np[0]:g}, {bins_np[-1]:g}] nm, {transition.size} matches)"
        )
    sflux_din12_indx = int(transition[0])

    # Energy-conservation diagnostic: raw trapezoidal integral vs. binned sum, over the part of the bin range the
    # file covers (the bins outside it are zero-filled).
    lo = max(bins_np[0], raw_lambda[0])
    hi = min(bins_np[-1], raw_lambda[-1])
    raw_left_indx = int(np.searchsorted(raw_lambda, lo, side="right"))
    raw_right_indx = int(np.searchsorted(raw_lambda, hi, side="right")) - 1
    sum_origin = 0.0
    for n in range(raw_left_indx, raw_right_indx):
        sum_origin += 0.5 * (raw_flux[n] + raw_flux[n + 1]) * (raw_lambda[n + 1] - raw_lambda[n])
    sum_origin += (
        0.5 * (float(np.interp(lo, raw_lambda, raw_flux)) + raw_flux[raw_left_indx]) * (raw_lambda[raw_left_indx] - lo)
    )
    sum_origin += (
        0.5
        * (float(np.interp(hi, raw_lambda, raw_flux)) + raw_flux[raw_right_indx])
        * (hi - raw_lambda[raw_right_indx])
    )

    sum_bin = dbin1 * np.sum(sflux_top[:sflux_din12_indx])
    sum_bin -= dbin1 * 0.5 * (sflux_top[0] + sflux_top[sflux_din12_indx - 1])
    sum_bin += dbin2 * np.sum(sflux_top[sflux_din12_indx:])
    sum_bin -= dbin2 * 0.5 * (sflux_top[sflux_din12_indx] + sflux_top[-1])

    if sum_origin > 0.0:
        logger.info(
            "The stellar flux is interpolated onto uniform grid of %s (<%s nm) and %s (>=%s nm) "
            "and conserving %.2f %% energy.",
            dbin1,
            dbin_12,
            dbin2,
            dbin_12,
            100 * sum_bin / sum_origin,
        )
    else:
        logger.warning("The stellar flux file %s is zero across the photolysis bins.", cfg.sflux_file)
    return {
        "sflux_top": sflux_top,
        "sflux_din12_indx": sflux_din12_indx,
    }
