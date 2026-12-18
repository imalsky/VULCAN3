"""Bound checks on the numeric knobs of a runtime config: values that would run to a silently wrong answer."""

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING, Any

import numpy as np

from .config import DT_MAX_S

if TYPE_CHECKING:
    from .config import Config


# Rejections before a force-accept; `_loop_body._decide_step`. The one value allowed.
_RETRY_BUDGET = 110


# Knobs `_validate_numerical_bounds` checks.
_FINITE_POSITIVE = (
    "Mp",
    "Rp",
    "rtol",
    "geom_conv_tol",
    "element_budget_tol",
    "drift_tol",
    "slope_min_hp_frac",
    "slope_min_cap",
    "slope_min_floor",
    "photo_lambda_min",
    "photo_lambda_max",
    "dttry",
)
# Loosest loose-branch slope threshold accepted, s^-1: 10x the shipped `slope_min_cap` and `slope_min_floor`. The slope
# test passes vacuously once slope_min reaches yconv_min / dt_lookback, a run-time value, so no bound follows from the
# config: these guard against a typo or a switched-off test, not a physical limit. `slope_min_hp_frac` needs none: a
# smaller one raises Kzz / (hp_frac Hp)^2, but the cap clips it.
_SLOPE_MIN_CAP_MAX = 1.0e-7
_SLOPE_MIN_FLOOR_MAX = 1.0e-9
_COUNTERS = (
    "count_min",
    "count_max",
    "update_frq",
    "conv_step",
    "hybrid_central_steps",
    "hybrid_central_steps_capped",
    "ini_update_photo_frq",
    "final_update_photo_frq",
    "print_prog_num",
    "save_evo_frq",
    "live_plot_frq",
)
# Read only under `use_adapt_rtol`.
_ADAPT_COUNTERS = ("adapt_rtol_dec_period", "adapt_rtol_inc_period")


def _as_float(raw: Any) -> float:
    """`float(raw)`, or NaN for a null, a string, a boolean or a non-number, so the caller's range check refuses it.

    A numeric string would pass here and then fail late in `int()` or arithmetic, and `true` would read as 1.
    """
    if isinstance(raw, (str, bool, np.bool_)):
        return math.nan
    try:
        return float(raw)
    except (TypeError, ValueError):
        return math.nan


def _validate_step_sizes(cfg: Config) -> list[str]:
    errors: list[str] = []
    dt_min, dt_max = _as_float(cfg.dt_min), _as_float(cfg.dt_max)
    if not dt_min < dt_max:
        errors.append(f"dt_min={cfg.dt_min!r} must be < dt_max={cfg.dt_max!r}.")
    # The retry budget is inert (notes "Parity ledger"): master's only give-up is dt_min. Another value, or a chain
    # that outlasts the budget, would force-accept a failed step above the floor.
    if _as_float(cfg.batch_max_retries) != _RETRY_BUDGET:
        errors.append(f"batch_max_retries={cfg.batch_max_retries} must be {_RETRY_BUDGET}.")
    # The first trial takes dttry as it is; the clamp to [dt_min, dt_max] acts only after it, so a larger dttry would
    # skip the step cap. One below dt_min is a short first step, as in VULCAN 2 (store.py:32, op.py:3119-3120).
    dttry = _as_float(cfg.dttry)
    if math.isfinite(dt_max) and math.isfinite(dttry) and dttry > dt_max:
        errors.append(f"dttry={cfg.dttry!r} (first trial step, s) must not exceed dt_max={dt_max:g}.")
    dt_var_min = _as_float(cfg.dt_var_min)
    if not (0.0 < dt_var_min and dt_max * dt_var_min**_RETRY_BUDGET < dt_min):
        errors.append(
            f"dt_var_min={cfg.dt_var_min!r} and dt_min={cfg.dt_min!r} must take a reject chain from {dt_max:g} s "
            f"below dt_min within {_RETRY_BUDGET} rejections."
        )
    return errors


def _validate_run_knobs(cfg: Config) -> list[str]:
    """Errors for nz, the steady-state look-back, dt_max, the orbit and the analytic Kzz knobs."""
    errors: list[str] = []
    nz = cfg.nz
    if isinstance(nz, bool) or not isinstance(nz, numbers.Integral):
        errors.append(f"nz={nz!r} must be an integer: write 100, not 1e2 or 100.0.")
    elif nz < 3:
        errors.append(
            f"nz={nz} must be >= 3: with nz <= 2 the interface grid is "
            "degenerate and the run completes on a meaningless column."
        )
    # At 1 or more the look-back slot is the one before the newest, so the test sees one step and any run reads as
    # converged.
    st_factor = _as_float(cfg.st_factor)
    if not 0.0 < st_factor < 1.0:
        errors.append(
            f"st_factor={cfg.st_factor!r} must be a fraction in (0, 1): the steady-state test compares the state with "
            "the one at that fraction of the run time."
        )
    # Beyond DT_MAX_S the Ros2 stage correction is as singular as the system (notes "Stage repair and element budget").
    dt_max = _as_float(cfg.dt_max)
    if dt_max > DT_MAX_S:
        errors.append(
            f"dt_max={cfg.dt_max!r} s exceeds config.DT_MAX_S={DT_MAX_S:g} s, the largest step the Ros2 stage repair "
            "resolves; lower it or drop the key so it is derived."
        )
    # The stellar flux scales as (r_star / orbit_radius)^2 and the two-stream step divides by edd.
    if bool(cfg.use_photo):
        for key, unit in (("orbit_radius", " (AU)"), ("r_star", " (solar radii)"), ("edd", "")):
            v = _as_float(getattr(cfg, key))
            if not (math.isfinite(v) and v > 0.0):
                errors.append(f"{key}={getattr(cfg, key)!r}{unit} must be finite and > 0.")
    # A negative Kzz is anti-diffusion; Pfunc raises K_p_lev to the 0.4 power. A file profile is checked on reading.
    for key in {"const": ("const_Kzz",), "Pfunc": ("K_max", "K_p_lev")}.get(cfg.Kzz_prof, ()):
        v = _as_float(getattr(cfg, key))
        if not (math.isfinite(v) and (v > 0.0 if key == "K_p_lev" else v >= 0.0)):
            errors.append(
                f"{key}={getattr(cfg, key)!r} must be finite and {'> 0' if key == 'K_p_lev' else '>= 0'} "
                f"(Kzz_prof={cfg.Kzz_prof})."
            )
    return errors


def _validate_numerical_bounds(cfg: Config) -> list[str]:
    """Errors for knob values that would run to a silently wrong answer.

    A value that raises later or ends in a visibly failed run (no
    convergence, a non-finite state) is left to do so.
    """
    errors: list[str] = []
    P_b, P_t = _as_float(cfg.P_b), _as_float(cfg.P_t)
    if not P_b > P_t > 0.0:
        errors.append(
            f"P_b={cfg.P_b!r} and P_t={cfg.P_t!r} (bottom and top pressure, dyne/cm^2) "
            "must be P_b > P_t > 0: inverted, the column has negative "
            "thickness and still runs."
        )
    # A NaN fails no `<= 0` test; gravity is G*Mp/Rp**2.
    for key in _FINITE_POSITIVE:
        raw = getattr(cfg, key)
        v = _as_float(raw)
        # element_budget_tol .inf switches the budget term off (open columns); drift_tol .inf is its default.
        off = key in ("element_budget_tol", "drift_tol") and v == math.inf
        if not ((math.isfinite(v) or off) and v > 0.0):
            errors.append(f"{key}={raw!r} must be finite and > 0.")
    errors.extend(_validate_slope_min(cfg))
    errors.extend(_validate_run_knobs(cfg))
    floor = _as_float(cfg.drift_mix_floor)
    if not 0.0 < floor < 1.0:
        errors.append(f"drift_mix_floor={cfg.drift_mix_floor!r} must be a fraction of the gas column in (0, 1).")
    # An inverted window runs on to an empty photolysis grid.
    if not _as_float(cfg.photo_lambda_min) < _as_float(cfg.photo_lambda_max):
        errors.append(
            f"photo_lambda_min={cfg.photo_lambda_min!r} must be < photo_lambda_max={cfg.photo_lambda_max!r} nm."
        )
    errors.extend(_validate_step_sizes(cfg))
    # int32 in the runner; the cadences are modulo divisors there (x % 0 does not raise in XLA). A one-slot
    # conv_step look-back compares the newest state with itself (op.py:1037 caps the look-back at count - conv_step).
    for key in (*_COUNTERS, *(_ADAPT_COUNTERS if bool(cfg.use_adapt_rtol) else ())):
        raw = getattr(cfg, key)
        v = _as_float(raw)
        low = 2 if key == "conv_step" else 1
        if not (math.isfinite(v) and v.is_integer() and low <= v < 2**31):
            errors.append(f"{key}={raw!r} must be an integer in [{low}, 2**31).")
    # A unit slip (degrees, percent) runs on to a plausible wrong answer.
    if not 0.0 <= _as_float(cfg.sl_angle) < math.pi / 2.0:
        errors.append(f"sl_angle={cfg.sl_angle!r} must be in [0, pi/2) radians.")
    if not 0.0 <= _as_float(cfg.humidity) <= 1.0:
        errors.append(f"humidity={cfg.humidity!r} must be a fraction in [0, 1].")
    # The element budget is measured relative to H, and a loss_ex entry outside
    # atom_list would be ignored without a word.
    atom_list = list(cfg.atom_list)
    loss_ex = list(cfg.loss_ex)
    if "H" not in atom_list:
        errors.append(f"atom_list={atom_list} must contain H: the element budget is measured relative to H.")
    if "H" in loss_ex or not set(loss_ex) <= set(atom_list):
        errors.append(
            f"loss_ex={loss_ex} must be a subset of atom_list={atom_list} "
            "without H (the element budget is measured relative to H)."
        )
    return errors


def _validate_slope_min(cfg: Config) -> list[str]:
    """Return errors for loose-branch slope settings that change what "converged" means without a word."""
    errors: list[str] = []
    # An inverted pair runs on: the floor would override the cap.
    if not _as_float(cfg.slope_min_floor) <= _as_float(cfg.slope_min_cap):
        errors.append(f"slope_min_floor={cfg.slope_min_floor!r} must be <= slope_min_cap={cfg.slope_min_cap!r}.")
    for key, bound in (("slope_min_cap", _SLOPE_MIN_CAP_MAX), ("slope_min_floor", _SLOPE_MIN_FLOOR_MAX)):
        v = _as_float(getattr(cfg, key))
        if math.isfinite(v) and v > bound:
            errors.append(
                f"{key}={v:g} s^-1 is above {bound:g}, 10x its shipped value: so loose a slope test lets a column that "
                f"has not settled count as converged. Set {key} <= {bound:g}."
            )
    return errors
