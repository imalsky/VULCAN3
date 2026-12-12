# size-limit-ok: the solver checks and their oracle children share one fixture set
"""The default solver path against the reference factor and solve pair.

`vulcan3.solver_fast` (`VULCAN3_SOLVER=fast|ffi`) against `solver` (`_oracles.block_thomas_diag_offdiag`). What must
hold, for both backends: the primal is the same solution (bit-identical for `fast`, residual-matched for the C++ `ffi`
kernel), the `custom_linear_solve` tangent agrees with differentiating through the LU and its linearised residual is
never worse, and vmap is consistent. Reverse mode agrees under `fast` and is refused under `ffi`. Random systems at
the VULCAN shape, then the real HD189 blocks at four dt (the W39b blocks in a
SNCHO child, slow-gated like the other W39b children). On a CUDA host the GPU
factor (Gauss-Jordan) and solve are also checked against the CPU kernel on
pivoting, tied, singular and extreme-range blocks and on the real blocks, and,
opt-in, under compute-sanitizer. A network wider than the CUDA kernel takes is
refused before anything launches (checked without a GPU).
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

if os.environ.get("VULCAN3_SOLVER") == "reference":
    pytest.skip(
        "VULCAN3_SOLVER=reference: solver_fast refuses to import under the "
        "reference solver, so the fast/ffi comparisons do not run",
        allow_module_level=True,
    )

from _helpers import load_adj_state
from _oracles import banded_solve, block_thomas_diag_offdiag

import vulcan3.solver_fast as fast_mod
from vulcan3 import _settings

ROOT = Path(__file__).resolve().parent.parent
DTS = (1e2, 3.8e4, 1e6, 1e11)
# CUDA kernel against the CPU kernel, normwise over the finite entries; they
# differ by reassociation and FMA contraction (measured up to 2.2e-14 here).
# The bar of the Gauss-Jordan factor's first layer (the CPU kernel's
# partial-pivot sweep).
KERNEL_RTOL = 1e-13
# The Gauss-Jordan factor beyond its first layer, and the solution on it: the
# Schur complements carry its inverse instead of the CPU kernel's LU
# substitution, which differ by roundoff times the block conditioning (cond
# <= 4e3 on KERNEL_CASES; a matrix-level numpy emulation reads up to 5.2e-14
# on `tie`, before the GPU's own FMA and reassociation).
GJ_KERNEL_RTOL = 1e-12
# The widest block the CUDA kernel takes (block_thomas_cuda.cu kGjMaxNi).
GJ_MAX_NI = 96
# (nz, ni, kind) of `_kernel_case` compared with the CPU kernel.
KERNEL_CASES = [
    (1, 5, "random"),
    (2, 7, "random"),
    (3, 16, "random"),
    (4, 33, "random"),
    (6, 64, "random"),
    (3, 16, "tie"),
    (3, 16, "singular"),
    (3, 16, "huge"),
]


@pytest.fixture(params=["fast", "ffi", "ffi2"])
def fast(request, monkeypatch):
    # `ffi` is the production GH200 solver: on a CUDA device it runs
    # libblock_thomas_cuda.so when that has been built (`--cuda`). Elsewhere it
    # would check only the C++ CPU twin, which no run uses, so its cases skip.
    # `ffi2` is `ffi` with its two-sided pair (VULCAN3_BT_SIDES=2); jit caches
    # traces by function, so its traces are cleared on the way in and out.
    if request.param.startswith("ffi"):
        if not fast_mod._on_cuda():
            pytest.skip(
                f"ffi is the GH200 CUDA solver and JAX's default backend here is "
                f"{jax.default_backend()!r}: its cases run only on a CUDA device "
                "(JAX_PLATFORMS=cuda)"
            )
        if shutil.which(os.environ.get("CXX", "c++")) is None:
            pytest.skip("no C++ compiler on PATH to build the ffi kernel")
        fast_mod.build()  # a compile error is a failure, not a missing prerequisite
    if request.param == "ffi2":
        monkeypatch.setattr(fast_mod, "BT_SIDES", 2)
        jax.clear_caches()
    monkeypatch.setattr(fast_mod, "BACKEND", "ffi" if request.param == "ffi2" else request.param)
    yield fast_mod
    if request.param == "ffi2":
        jax.clear_caches()


def _rel(a, b):
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(a)))


def _resid(diag, sup, sub, x, b):
    return float(jnp.max(jnp.abs(fast_mod._matvec(diag, sup, sub, x) - b)) / jnp.max(jnp.abs(b)))


def _cand(diag, sup, sub, rhs):
    return fast_mod.solve(fast_mod.factor(diag, sup, sub), rhs)


def _system(nz, ni, seed, boost, scale):
    rng = np.random.default_rng(seed)
    return (
        jnp.asarray(rng.standard_normal((nz, ni, ni)) + boost * np.eye(ni)),
        jnp.asarray(rng.standard_normal((nz - 1, ni)) * scale),
        jnp.asarray(rng.standard_normal((nz - 1, ni)) * scale),
        jnp.asarray(rng.standard_normal((nz, ni))),
    )


def compare(diag, sup, sub, rhs, tans, seed=1):
    """Both arms jitted (the production condition).

    Returns a dict of the agreement numbers; the callers assert on them.
    """
    x0, dx0 = jax.jit(lambda *a: jax.jvp(block_thomas_diag_offdiag, a, tans))(diag, sup, sub, rhs)
    x1, dx1 = jax.jit(lambda *a: jax.jvp(_cand, a, tans))(diag, sup, sub, rhs)
    w = jnp.asarray(np.random.default_rng(seed).standard_normal(rhs.shape))
    g0 = jax.jit(jax.grad(lambda *a: jnp.sum(w * block_thomas_diag_offdiag(*a)), argnums=(0, 1, 2, 3)))(
        diag, sup, sub, rhs
    )
    grad_cand = jax.jit(jax.grad(lambda *a: jnp.sum(w * _cand(*a)), argnums=(0, 1, 2, 3)))
    if fast_mod.BACKEND == "ffi":  # the kernel has no transpose: reverse mode is refused
        with pytest.raises(TypeError, match="transpose_solve"):
            grad_cand(diag, sup, sub, rhs)
        g1 = g0
    else:
        g1 = grad_cand(diag, sup, sub, rhs)
    batched = jax.jit(jax.vmap(_cand))(*(jnp.stack([a, a]) for a in (diag, sup, sub, rhs)))
    # the linearised equation A dx = db - dA x, satisfied by the exact tangent
    b_lin = tans[3] - fast_mod._matvec(tans[0], tans[1], tans[2], x0)
    # the rhs-cotangent solves the transposed system, A^T g = w
    diag_t = jnp.swapaxes(diag, 1, 2)

    def gres(g):
        return _resid(diag_t, sub, sup, g, w)

    # the backward-stable third arm of each, on the SAME b_lin and w
    return {
        "primal_equal": bool(jnp.array_equal(x0, x1)),
        "primal_rel": _rel(x0, x1),
        "resid_cur": _resid(diag, sup, sub, x0, rhs),
        "resid_cand": _resid(diag, sup, sub, x1, rhs),
        "tangent_rel": _rel(dx0, dx1),
        "tres_cur": _resid(diag, sup, sub, dx0, b_lin),
        "tres_cand": _resid(diag, sup, sub, dx1, b_lin),
        "grad_rel": max(_rel(a, b) for a, b in zip(g0, g1, strict=False)),
        "gres_cur": gres(g0[3]),
        "gres_cand": gres(g1[3]),
        "resid_dense": _resid(diag, sup, sub, banded_solve(diag, sup, sub, rhs), rhs),
        "tres_dense": _resid(diag, sup, sub, banded_solve(diag, sup, sub, b_lin), b_lin),
        "gres_dense": _resid(diag_t, sub, sup, banded_solve(diag_t, sub, sup, w), w),
        "vmap_rel": max(_rel(batched[0], x1), _rel(batched[1], x1)),
        "resid_vmap": max(_resid(diag, sup, sub, batched[i], rhs) for i in (0, 1)),
    }


def test_fast_matches_reference_on_random_system(fast):
    # ni 96, the widest the CUDA kernel takes: the full Gauss-Jordan tile and the
    # solve's 3 register rows per lane
    diag, sup, sub, rhs = _system(120, GJ_MAX_NI, 42, boost=1e10, scale=1e-3)
    tans = _system(120, GJ_MAX_NI, 43, boost=0.0, scale=1e-3)
    r = compare(diag, sup, sub, rhs, tans)
    if fast.BACKEND == "fast":
        assert r["primal_equal"], r
    else:
        assert r["primal_rel"] < 1e-10, r
    assert r["tangent_rel"] < 1e-8, r
    assert r["grad_rel"] < 1e-8, r
    assert r["vmap_rel"] < 1e-12, r


@pytest.mark.parametrize("nested", [False, True])
def test_ffi_solve_takes_a_stack_of_rhs_on_shared_factors(fast, nested):
    """The tangent directions' pattern: several right-hand sides on ONE factorisation.

    Flat and inside an outer vmap over lanes. The stack must equal the single solves bit for bit, and
    (vmap_method="expand_dims") the lowered custom call must keep the factors' direction axis at 1 instead of one
    copy of `lu` per direction.
    """
    if fast.BACKEND != "ffi":
        pytest.skip("the stacked-rhs handler is the C++ kernel's")
    nz, ni, ndir = 12, 7, 3
    if nested:  # outer vmap over 2 lanes (all operands batched) around the inner
        lanes = [_system(nz, ni, 11 + i, boost=1e3, scale=1e-3) for i in range(2)]
        f = jax.vmap(fast.factor)(*(jnp.stack([ln[j] for ln in lanes]) for j in range(3)))
        b = jnp.stack([jnp.stack([ln[3] * (1.0 + 0.1 * k) for k in range(ndir)]) for ln in lanes])
        fn = jax.jit(jax.vmap(lambda fa, bs: jax.vmap(fast.solve, in_axes=(None, 0))(fa, bs)))
        want = jnp.stack(
            [jnp.stack([jax.jit(fast.solve)(jax.tree.map(lambda a, i=i: a[i], f), r) for r in b[i]]) for i in range(2)]
        )
    else:
        diag, sup, sub, rhs = _system(nz, ni, 11, boost=1e3, scale=1e-3)
        f = fast.factor(diag, sup, sub)
        b = jnp.stack([rhs * (1.0 + 0.1 * k) for k in range(ndir)])
        fn = jax.jit(jax.vmap(fast.solve, in_axes=(None, 0)))
        want = jnp.stack([jax.jit(fast.solve)(f, r) for r in b])
    assert np.array_equal(np.asarray(fn(f, b)), np.asarray(want))

    txt = fn.lower(f, b).as_text()
    sig = next(ln for ln in txt.splitlines() if "vulcan_bt_solve" in ln).split("} : ")[-1]
    print(f"\nnested={nested} vulcan_bt_solve{sig.strip()}")
    lead = "2x1x" if nested else "1x"
    assert re.match(rf"\(tensor<{lead}{nz}x{ni}x{ni}xf64>,", sig), sig
    # ... and nothing anywhere in the module materialises `lu` once per direction
    copied = f"tensor<{'2x' if nested else ''}{ndir}x{nz}x{ni}x{ni}xf64>"
    assert copied not in txt, copied


def _cuda_device():
    try:
        dev = jax.devices("cuda")[0]
    except RuntimeError:
        pytest.skip("no CUDA device visible to JAX: the CUDA kernel is not checked")
    if not fast_mod._CUDA_LIB.exists():
        pytest.skip(f"{fast_mod._CUDA_LIB.name} not built (python -m vulcan3.solver_fast --cuda)")
    return dev


def _kernel_case(nz, ni, kind):
    """Blocks without a diagonal boost, so rows swap.

    `tie`: rows 2 and 5 tie for the first pivot (bit-equal |a|). `singular`: a duplicated row gives a zero pivot.
    `huge`: row 7, scaled by 2^1003, is the first pivot, beyond the 2^1000 up to which the Gauss-Jordan pivot step
    multiplies by 1 / piv (block_thomas_cuda.cu kGjRcpPivMax), so the warp divides; it stays finite through the
    sweep.
    """
    d, s, c, r = (np.array(a) for a in _system(nz, ni, ni, boost=0.0, scale=1.0))
    if kind == "tie":
        d[0, 2, 0] = 10.0 * np.abs(d[0, :, 0]).max()
        d[0, 5] = d[0, 2] + 0.25
        d[0, 5, 0] = -d[0, 2, 0]
    elif kind == "singular":
        d[0, 3] = d[0, 1]
    elif kind == "huge":
        d[0, 7, 0] = 3.0 * np.abs(d[0, :, 0]).max()
        d[0, 7] *= 2.0**1003
    return d, s, c, r


def _kernel_run(device, d, s, c, r):
    """Raw factor and solve of the ffi kernel on `device`: [lu, perm, x, xs], xs the solve of (r, 2r, -r).

    Fresh traces, so a patched `fast_mod.BT_SIDES` takes effect.
    """
    a = [jax.device_put(jnp.asarray(v), device) for v in (d, s, c, r, np.stack([r, 2.0 * r, -r]))]
    lu, perm = jax.jit(lambda *v: fast_mod._ffi_factor(*v))(*a[:3])
    x = jax.jit(lambda *v: fast_mod._ffi_solve(*v))(lu, perm, a[1], a[2], a[3])
    stacked = jax.vmap(lambda *v: fast_mod._ffi_solve(*v), in_axes=(None, None, None, None, 0))
    xs = jax.jit(stacked)(lu, perm, a[1], a[2], a[4])
    return [np.asarray(v) for v in (lu, perm, x, xs)]


def _assert_close(got, ref, rtol, name, same_nonfinite=True):
    """Check `got` is finite where `ref` is, within rtol * max |ref| there; return the normwise difference.

    With `same_nonfinite` it also holds `ref`'s inf/nan values elsewhere.
    """
    fin = np.isfinite(ref)
    np.testing.assert_array_equal(np.isfinite(got), fin, err_msg=name)
    if same_nonfinite:
        np.testing.assert_array_equal(np.where(fin, 0.0, got), np.where(fin, 0.0, ref), err_msg=name)
    err, scale = np.abs(got[fin] - ref[fin]).max(initial=0.0), np.abs(ref[fin]).max(initial=0.0)
    assert err <= rtol * scale, (name, err, scale)
    return err / scale if scale else 0.0


@pytest.mark.parametrize("sides", [1, 2])
@pytest.mark.parametrize(("nz", "ni", "kind"), KERNEL_CASES)
def test_cuda_kernel_matches_cpu_kernel(nz, ni, kind, sides, monkeypatch):
    """Raw factor and solve (one rhs and a stack on the same factors) of the CUDA kernel against the CPU kernel.

    Cases are `_kernel_case`. On `tie` the smaller row must win on both; on `singular` both kernels must put inf/nan in
    the same places, and the same values there in the first layer (beyond it the Gauss-Jordan inverse of the singular
    block is non-finite everywhere, as the CPU kernel's, but not with the same inf/nan mix; a numpy emulation reads
    two infs for nans in lu, all-nan solutions on both). Permutations are equal in every layer, the first layer's lu
    within KERNEL_RTOL, the rest of lu and the solutions within GJ_KERNEL_RTOL. With `sides` 2 (VULCAN3_BT_SIDES) both
    run the two-sided pair, whose layers above the meeting layer must be the one-sided CUDA factor's bit for bit and
    whose solutions must be the one-sided ones within GJ_KERNEL_RTOL (measured up to 4.4e-14, on `tie`); the same
    holds for the system upside down, which puts the case's special block in the bottom-up half.
    """
    dev = _cuda_device()
    d, s, c, r = _kernel_case(nz, ni, kind)
    if sides == 2:
        one = _kernel_run(dev, d, s, c, r)
        monkeypatch.setattr(fast_mod, "BT_SIDES", 2)
    cpu = _kernel_run(jax.devices("cpu")[0], d, s, c, r)
    gpu = _kernel_run(dev, d, s, c, r)
    np.testing.assert_array_equal(gpu[1], cpu[1])
    if kind == "tie":
        assert cpu[1][0, 0] == 2, cpu[1][0]
    elif kind == "singular":
        assert not np.isfinite(cpu[2]).all()
    else:
        assert (cpu[1] != np.arange(ni)).any()
    errs = {"lu[0]": _assert_close(gpu[0][0], cpu[0][0], KERNEL_RTOL, "lu[0]")}
    for name, i in (("lu", 0), ("x", 2), ("stacked x", 3)):
        errs[name] = _assert_close(gpu[i], cpu[i], GJ_KERNEL_RTOL, name, same_nonfinite=False)
    if sides == 2:
        top = nz // 2  # block_thomas_common.h bt_meeting_layer
        assert gpu[0][:top].tobytes() == one[0][:top].tobytes()
        assert np.array_equal(gpu[1][:top], one[1][:top])
        for name, i in (("x vs one-sided", 2), ("stacked x vs one-sided", 3)):
            errs[name] = _assert_close(gpu[i], one[i], GJ_KERNEL_RTOL, name, same_nonfinite=False)
        # the system upside down: the case's special first block is now the last, eliminated by the bottom-up half
        flip = [np.ascontiguousarray(a[::-1]) for a in (d, c, s, r)]
        f_gpu, f_cpu = (_kernel_run(dv, *flip) for dv in (dev, jax.devices("cpu")[0]))
        np.testing.assert_array_equal(f_gpu[1], f_cpu[1])
        errs["flipped x"] = _assert_close(f_gpu[2], f_cpu[2], GJ_KERNEL_RTOL, "flipped x", same_nonfinite=False)
        errs["flipped x vs one-sided"] = _assert_close(
            f_gpu[2][::-1], one[2], GJ_KERNEL_RTOL, "flipped x vs one-sided", same_nonfinite=False
        )
    print(f"\n{nz}_{ni}_{kind} sides {sides} vs CPU kernel: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))


@pytest.mark.parametrize(
    ("ni", "cuda", "refused"), [(GJ_MAX_NI + 1, True, True), (GJ_MAX_NI, True, False), (GJ_MAX_NI + 1, False, False)]
)
def test_cuda_ffi_refuses_more_than_96_species(ni, cuda, refused, monkeypatch):
    """`ffi` on a CUDA backend refuses ni > GJ_MAX_NI while the step is traced, before the kernel library is loaded.

    ni = 96 on CUDA, and any ni on the CPU kernel, go on to load it. No GPU needed: the platform query and the loader
    are patched.
    """

    class LoadedError(Exception):
        pass

    def load():
        raise LoadedError

    monkeypatch.setattr(fast_mod, "BACKEND", "ffi")
    monkeypatch.setattr(fast_mod, "_on_cuda", lambda: cuda)
    monkeypatch.setattr(fast_mod, "_register", load)
    assert fast_mod.CUDA_MAX_NI == GJ_MAX_NI
    diag, sup, sub, _ = _system(2, ni, 0, boost=10.0, scale=1.0)
    with pytest.raises(ValueError if refused else LoadedError) as e:
        jax.jit(lambda *a: fast_mod.factor(*a))(diag, sup, sub)  # a fresh trace
    if refused:
        assert str(e.value) == (
            "the CUDA ffi solver handles at most 96 species per layer "
            f"(this network has ni={ni}); run with VULCAN3_SOLVER=fast"
        )


_SANITIZER_CHILD = r"""
import os
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
import vulcan3.solver_fast as fast_mod
dev = jax.devices("cuda")[0]
# ni 89 (SNCHO) and 96 (the widest the kernel takes) in the one-buffer run only:
# two buffers exceed a sm_89 card
one_buf = os.environ["VULCAN3_BT_BUFFERS"] == "1"
for nz, ni in [(1, 5), (3, 16), (4, 33), (6, 64)] + [(3, 89), (2, 96)] * one_buf:
    rng = np.random.default_rng(ni)
    d, s, c, r = (jax.device_put(jnp.asarray(a), dev) for a in (
        rng.standard_normal((nz, ni, ni)), rng.standard_normal((nz - 1, ni)),
        rng.standard_normal((nz - 1, ni)), rng.standard_normal((nz, ni))))
    lu, perm = jax.jit(fast_mod._ffi_factor)(d, s, c)
    xs = jax.jit(jax.vmap(fast_mod._ffi_solve, in_axes=(None, None, None, None, 0)))(
        lu, perm, s, c, jnp.stack([r, 2.0 * r, -r]))
    assert np.isfinite(np.asarray(xs)).all(), (nz, ni)
"""


@pytest.mark.parametrize("sides", ["1", "2"])
@pytest.mark.parametrize("buffers", ["1", "2"])
@pytest.mark.parametrize("tool", ["memcheck", "racecheck", "synccheck", "initcheck"])
def test_cuda_kernel_under_compute_sanitizer(tool, buffers, sides):
    """Opt-in: set VULCAN3_COMPUTE_SANITIZER to the compute-sanitizer binary.

    The CUDA factor and a stacked solve on small pivoting shapes run under each tool, with the one- and two-buffer solve
    variants, one- and two-sided, and any report fails. XLA's platform allocator gives each buffer its own allocation,
    so memcheck sees an overrun past it; command buffers are off, so the launches are plain.
    """
    exe = os.environ.get("VULCAN3_COMPUTE_SANITIZER")
    if not exe:
        pytest.skip("set VULCAN3_COMPUTE_SANITIZER to the compute-sanitizer binary to run")
    if not fast_mod._CUDA_LIB.exists():
        pytest.skip(f"{fast_mod._CUDA_LIB.name} not built (python -m vulcan3.solver_fast --cuda)")
    env = {k: v for k, v in os.environ.items() if k != "JAX_PLATFORMS"}
    env.update(
        XLA_PYTHON_CLIENT_ALLOCATOR="platform",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_FLAGS="--xla_gpu_enable_command_buffer=",
        VULCAN3_BT_BUFFERS=buffers,
        VULCAN3_SOLVER="ffi",
        VULCAN3_BT_SIDES=sides,
    )
    res = subprocess.run(
        [exe, "--tool", tool, "--error-exitcode", "1", sys.executable, "-c", _SANITIZER_CHILD],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        check=False,
    )
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]


# The one- and two-buffer CUDA solve kernels run the same operations in the
# same order, so their outputs must be equal byte for byte, nan payloads
# included (the factor has one variant). VULCAN3_BT_BUFFERS is read once per
# process, so each setting runs in its own child; the child captures the
# stage-1 systems on the CPU and returns them too, so the comparisons also
# prove both children solved the same bytes. The same runs check the factor
# on the real blocks, and the two-sided pair (VULCAN3_BT_SIDES=2, children of
# its own) against the one-sided kernels.
BUFFER_DTS = (3.8e4, 1e6, 1e11)
_BUFFER_NETS = {  # fixture, config, the child's network environment
    "HD189": ("adj_state_hd189.npz", {"VULCAN3_NETWORK": "thermo/NCHO_photo_network.txt"}),
    "W39b": (
        "adj_state_w39b.npz",
        {"VULCAN3_NETWORK": "thermo/SNCHO_photo_network_2025.txt", "VULCAN3_ATOM_LIST": "H,O,C,N,S"},
    ),
}
_BUFFERS_CHILD = r"""
import os, sys
import numpy as np
repo, fixture, cfg_name, out = sys.argv[1:5]
sys.path.insert(0, os.path.join(repo, "tests"))
import jax, jax.numpy as jnp
from test_solver_fast import BUFFER_DTS, _kernel_case, capture_stage1
import vulcan3.solver_fast as fast_mod
cpu, dev = jax.devices("cpu")[0], jax.devices("cuda")[0]
with jax.default_device(cpu):
    cases = {f"dt{dt:g}": [np.asarray(a) for a in capture_stage1(fixture, cfg_name, dt)]
             for dt in BUFFER_DTS}
if cfg_name == "HD189":
    cases.update((kind, _kernel_case(3, 16, kind)) for kind in ("tie", "singular"))
res = {}
for name, (d, s, c, r) in cases.items():
    a = [jax.device_put(jnp.asarray(v), dev) for v in (d, s, c, np.stack([r, 2.0 * r, -r]))]
    lu, perm = jax.jit(fast_mod._ffi_factor)(*a[:3])
    x = jax.jit(jax.vmap(fast_mod._ffi_solve, in_axes=(None, None, None, None, 0)))(lu, perm, *a[1:])
    for k, v in zip(("diag", "sup", "sub", "rhs", "lu", "perm", "x"), (d, s, c, r, lu, perm, x)):
        res[f"{name}/{k}"] = np.asarray(v)
np.savez(out, **res)
"""


@pytest.fixture(scope="module")
def buffer_variants(tmp_path_factory):
    """Per network, each child's output, runs[buffers] and runs[buffers + "/sides2"].

    Where the two-buffer kernels do not fit the GPU, runs["no_two_buffers"] holds the reason instead of their outputs.
    """
    runs = {}

    def run(net):
        if net in runs:
            return runs[net]
        fixture, net_env = _BUFFER_NETS[net]
        out, tmp = {}, tmp_path_factory.mktemp(net)
        for buffers, sides in (("1", "1"), ("1", "2"), ("2", "1"), ("2", "2")):
            env = {k: v for k, v in os.environ.items() if k != "JAX_PLATFORMS"}
            env.update(net_env, VULCAN3_BT_BUFFERS=buffers)
            key = buffers
            if sides == "2":
                env.update(VULCAN3_SOLVER="ffi", VULCAN3_BT_SIDES=sides)
                key += "/sides2"
            path = tmp / f"buffers{buffers}_sides{sides}.npz"
            res = subprocess.run(
                [sys.executable, "-c", _BUFFERS_CHILD, str(ROOT), fixture, net, str(path)],
                capture_output=True,
                text=True,
                env=env,
                cwd=ROOT,
                timeout=900,
                check=False,
            )
            if buffers == "2" and res.returncode and "shared memory per block" in res.stderr:
                out["no_two_buffers"] = next(ln for ln in res.stderr.splitlines() if "shared memory per block" in ln)
                break
            assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]
            out[key] = dict(np.load(path))
        runs[net] = out
        return out

    return run


def _buffer_runs(net, buffer_variants, two_buffers=True):
    """`buffer_variants(net)`; skips without a CUDA device, the fixture, or (if asked) room for two buffers."""
    _cuda_device()
    fixture = _BUFFER_NETS[net][0]
    if not (ROOT / "tests" / "data" / fixture).exists():
        pytest.skip(f"{fixture} missing")
    runs = buffer_variants(net)
    if two_buffers and "no_two_buffers" in runs:
        pytest.skip(f"two-buffer kernel does not fit this GPU: {runs['no_two_buffers']}")
    return runs


@pytest.mark.parametrize("sides", ["", "/sides2"])
@pytest.mark.parametrize(
    ("net", "case"),
    [(net, f"dt{dt:g}") for net in _BUFFER_NETS for dt in BUFFER_DTS] + [("HD189", "tie"), ("HD189", "singular")],
)
def test_one_buffer_kernels_are_bitwise_the_two_buffer_ones(net, case, sides, buffer_variants):
    """The factor (lu, perm) and a three-rhs solve (x) of the one-buffer kernels against the two-buffer ones.

    Cases: the real stage-1 blocks of both networks at the run's
    dt, 1e6 and dt_max, and `_kernel_case`'s tie and singular blocks; one- and two-sided.
    """
    runs = _buffer_runs(net, buffer_variants)
    two, one = runs["2" + sides], runs["1" + sides]
    for k in ("diag", "sup", "sub", "rhs", "lu", "perm", "x"):
        assert two[f"{case}/{k}"].tobytes() == one[f"{case}/{k}"].tobytes(), k
    assert np.isfinite(one[f"{case}/x"]).all() != (case == "singular")


@pytest.mark.parametrize(("net", "case"), [(net, f"dt{dt:g}") for net in _BUFFER_NETS for dt in BUFFER_DTS])
def test_gauss_jordan_factor_on_real_blocks(net, case, buffer_variants):
    """The CUDA kernel against the CPU kernel on the real stage-1 blocks.

    This is the two-buffer child; the one-buffer one is bitwise it. Beyond the first layer the Schur complements carry
    the Gauss-Jordan inverse, so the solution is judged by its residual with check_real_blocks' bar: no worse than
    max(2x the CPU kernel's, 10x LAPACK gbsv's). The first layer's lu and the permutations are compared in the
    printout only.
    """
    gpu = _buffer_runs(net, buffer_variants)["2"]
    diag, sup, sub, rhs = (gpu[f"{case}/{k}"] for k in ("diag", "sup", "sub", "rhs"))
    lu_cpu, perm_cpu, x_cpu, _ = _kernel_run(jax.devices("cpu")[0], diag, sup, sub, rhs)
    x_gpu = jnp.asarray(gpu[f"{case}/x"][0])  # the rhs r of (r, 2r, -r)
    assert bool(jnp.isfinite(x_gpu).all())
    diag, sup, sub, rhs = (jnp.asarray(a) for a in (diag, sup, sub, rhs))
    res_gpu, res_cpu = _resid(diag, sup, sub, x_gpu, rhs), _resid(diag, sup, sub, jnp.asarray(x_cpu), rhs)
    res_dense = _resid(diag, sup, sub, banded_solve(diag, sup, sub, rhs), rhs)
    same = np.mean([np.array_equal(a, b) for a, b in zip(gpu[f"{case}/perm"], perm_cpu, strict=False)])
    print(
        f"\n{net} {case}: residual gpu {res_gpu:.2e}, CPU kernel {res_cpu:.2e}, gbsv {res_dense:.2e}; "
        f"x rel diff {_rel(jnp.asarray(x_cpu), x_gpu):.1e}; lu[0] rel diff "
        f"{_rel(jnp.asarray(lu_cpu[0]), jnp.asarray(gpu[f'{case}/lu'][0])):.1e}; "
        f"perm equal in {same:.1%} of layers"
    )
    assert res_gpu <= max(2.0 * res_cpu, 10.0 * res_dense) + 1e-12, (res_gpu, res_cpu, res_dense)


@pytest.mark.parametrize(("net", "case"), [(net, f"dt{dt:g}") for net in _BUFFER_NETS for dt in BUFFER_DTS])
def test_two_sided_kernels_on_real_blocks(net, case, buffer_variants):
    """The two-sided pair (VULCAN3_BT_SIDES=2) against the one-sided kernels on the real stage-1 blocks.

    Both one-buffer children, which fit every GPU (the two-buffer ones are bitwise the same, tested above). The layers
    above the meeting layer are the one-sided factor's bit for bit; the rest
    eliminate from the other end, so the solution is judged by its residual with check_real_blocks' bar: no worse than
    max(2x the one-sided kernel's, 10x LAPACK gbsv's). The solutions' difference is printed.
    """
    runs = _buffer_runs(net, buffer_variants, two_buffers=False)
    one, two = runs["1"], runs["1/sides2"]
    for k in ("diag", "sup", "sub", "rhs"):
        assert one[f"{case}/{k}"].tobytes() == two[f"{case}/{k}"].tobytes(), k
    top = one[f"{case}/diag"].shape[0] // 2  # block_thomas_common.h bt_meeting_layer
    for k in ("lu", "perm"):
        assert one[f"{case}/{k}"][:top].tobytes() == two[f"{case}/{k}"][:top].tobytes(), k
    diag, sup, sub, rhs = (jnp.asarray(one[f"{case}/{k}"]) for k in ("diag", "sup", "sub", "rhs"))
    x_one, x_two = jnp.asarray(one[f"{case}/x"][0]), jnp.asarray(two[f"{case}/x"][0])  # the rhs r of (r, 2r, -r)
    assert bool(jnp.isfinite(x_two).all())
    res_two, res_one = _resid(diag, sup, sub, x_two, rhs), _resid(diag, sup, sub, x_one, rhs)
    res_dense = _resid(diag, sup, sub, banded_solve(diag, sup, sub, rhs), rhs)
    print(
        f"\n{net} {case}: residual two-sided {res_two:.2e}, one-sided {res_one:.2e}, gbsv {res_dense:.2e}; "
        f"x rel diff {_rel(x_one, x_two):.1e}"
    )
    assert res_two <= max(2.0 * res_one, 10.0 * res_dense) + 1e-12, (res_two, res_one, res_dense)


def capture_stage1(fixture: str, cfg_name: str, dt: float):
    """Return the stage-1 system `_ros2_stages` assembles from a saved converged state.

    Recorded by wrapping the solver entry points the step imports.
    """
    from vulcan3 import jax_step

    atm, net, y, k_arr = load_adj_state(fixture, cfg_name)
    cap: dict = {}
    f0, s0 = jax_step.factor_block_thomas_diag_offdiag, jax_step.solve_block_thomas_diag_offdiag

    def rec_f(diag, sup, sub):
        cap["A"] = (diag, sup, sub)
        return f0(diag, sup, sub)

    def rec_s(factors, rhs, **kw):
        cap.setdefault("rhs", []).append(rhs)
        return s0(factors, rhs, **kw)

    jax_step.factor_block_thomas_diag_offdiag, jax_step.solve_block_thomas_diag_offdiag = rec_f, rec_s
    try:
        jax_step._ros2_stages(y, k_arr, jnp.float64(dt), atm, net, None)
    finally:
        jax_step.factor_block_thomas_diag_offdiag, jax_step.solve_block_thomas_diag_offdiag = f0, s0
    diag, sup, sub = cap["A"]
    return diag, sup, sub, cap["rhs"][0]


def check_real_blocks(fixture: str, cfg_name: str, backend: str):
    """Assert the agreement bars on the real blocks at DTS; returns the rows.

    Also run by the SNCHO child for W39b.
    """
    fast_mod.BACKEND = backend
    rows = []
    for dt in DTS:
        diag, sup, sub, rhs = capture_stage1(fixture, cfg_name, dt)
        ni = diag.shape[1]
        c0 = 1.0 / ((1.0 + 2.0**-0.5) * dt)
        ks = jax.random.split(jax.random.PRNGKey(0), 4)
        # direction: the dt shift on the diagonal plus 1e-3 relative noise on every operand
        tans = (
            -c0 * jnp.broadcast_to(jnp.eye(ni), diag.shape)
            + 1e-3 * jnp.abs(diag) * jax.random.normal(ks[0], diag.shape),
            1e-3 * jnp.abs(sup) * jax.random.normal(ks[1], sup.shape),
            1e-3 * jnp.abs(sub) * jax.random.normal(ks[2], sub.shape),
            1e-3 * jnp.abs(rhs) * jax.random.normal(ks[3], rhs.shape),
        )
        r = compare(diag, sup, sub, rhs, tans)
        r["dt"] = dt
        rows.append(r)
    print(f"\n{backend} {fixture}:")
    for r in rows:
        print("  " + " ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    # `fast` runs the reference scans, so its tangent differs from AD-through-LU
    # only by the rule; the C++ LU has its own roundoff on cond ~1e18 blocks, so
    # for `ffi` the direct tangent comparison is a loose sanity bar and the
    # linearised residual (tres) is the accuracy statement. The normwise
    # residuals of the tangent and cotangent are eps x (|A||x|/|b|) for ANY
    # backward-stable solve on these blocks (1e14..1e23 for a random rhs), so
    # they are only compared between arms, never to a fixed bar.
    #
    # Both residuals need a THIRD arm. On the HD189 fixture (normwise
    # `gres`, ref / ffi / gbsv):
    #     dt 1e2    2.546e-02 / 5.223e-02 / 3.467e-02
    #     dt 1e6    3.026e+02 / 1.957e+02 / 8.394e+01
    #     dt 1e11   2.111e+08 / 1.657e+08 / 3.843e+03
    # A backward-stable LAPACK solve of the SAME transposed system lands
    # BETWEEN the two arms at dt 1e2, so "ffi <= 2x ref" there is not a
    # statement about the kernel -- it is which of two non-backward-stable
    # residuals happens to be smaller on the column the fixture was built
    # from, and it failed by 2.6% on a rebuilt one. `10x` the gbsv residual is
    # a bar no correct kernel reaches by noise (6.6x headroom at dt 1e2) and
    # one a broken transpose cannot pass. The tangent residual `tres` has the
    # same character (ref / fast / gbsv on the rebuilt fixture, two machines
    # and the GH200 agreeing on the miss):
    #     dt 1e2    6.81e-07 / 4.46e-07 / 1.77e-07
    #     dt 3.8e4  8.52e-05 / 9.85e-05 / 8.51e-05
    #     dt 1e6    1.85e-03 / 5.01e-03 / 3.44e-03
    #     dt 1e11   4.05e+00 / 4.15e+00 / 6.95e-01
    # At dt 1e6 the `fast` arm (the reference scans under a custom_linear_solve
    # rule) sits 2.7x the reference and 1.5x gbsv while the tangents themselves
    # agree to 8.7e-7, so the 2x arm-to-arm bar failed for the same reason.
    # The kernel's tangent against AD-through-LU: 8.5e-4 (CPU kernel) and
    # 1.3e-3 (GH200) at dt 1e6, where the reference itself is
    # 1.7e-4 from the gbsv tangent and the kernel 6.8e-4, with the three
    # residuals at 1.9e-3 / 2.0e-3 / 3.4e-3: on these blocks the residual is
    # the accuracy statement and this is the loose sanity bar.
    # ffi bar: W39b reads 1.5e-2 on the x86 CPU kernel at dt 1e6; a wrong tangent reads ~0.66.
    tangent_bar = 1e-5 if backend == "fast" else 5e-2
    for r in rows:
        if backend == "fast":
            assert r["primal_equal"], r
        else:  # the same third-arm bar as tres/gres below
            assert r["resid_cand"] <= max(2.0 * r["resid_cur"], 10.0 * r["resid_dense"]) + 1e-12, r
        # at dt=1e11 the reference tangent residual is itself O(1) (the
        # off-run-path conditioning regime): nothing to match there. The same
        # holds for the gradient: on the W39b 2025-network fixture the two
        # arms' gradients differ there by 1.2e-6 (arm64) / 5.0e-6 (x86-64)
        # at a cotangent residual of 9e8 / 1e8.
        if r["dt"] <= 1e6:
            assert r["tangent_rel"] < tangent_bar, r
            assert r["tres_cand"] <= max(2.0 * r["tres_cur"], 10.0 * r["tres_dense"]), r
            assert r["gres_cand"] <= max(2.0 * r["gres_cur"], 10.0 * r["gres_dense"]), r
            if backend == "fast":  # the transpose runs on factors bitwise equal to the reference's
                assert r["grad_rel"] < 1e-6, r
        # The vmapped solve is judged by its residual, and by solution
        # agreement wherever batching does not change the arithmetic: on CPU
        # (measured 0 for both backends) and for the kernel on any device
        # (one thread block per lane, the same code batched or not). The
        # `fast` scans on the GH200 lower to a different cuSOLVER LU when
        # batched, and the solutions differ by roundoff amplified by the block
        # conditioning (1.6e-9 at dt 1e2 up to 1.3e-3 at dt 1e11).
        assert r["resid_vmap"] <= 2.0 * r["resid_cand"] + 1e-12, r
        if backend == "ffi" or jax.default_backend() == "cpu":
            assert r["vmap_rel"] < 1e-12, r
    return rows


@pytest.mark.skipif(
    not (ROOT / "tests" / "data" / "adj_state_hd189.npz").exists(),
    reason="HD189 adjoint fixture missing",
)
@pytest.mark.slow
def test_fast_on_real_hd189_blocks(fast):
    check_real_blocks("adj_state_hd189.npz", "HD189", fast.BACKEND)


def check_matrix_free(fixture: str, cfg_name: str, backend: str):
    """`_ros2_stages` gives the solve a matrix-free operator so a tangent never builds the dense dA per direction.

    On a real fixture, free and with pinned rows: (1) the operator equals the dense block's `_matvec` to roundoff
    and a pinned row is exactly `c0 x`; (2) the step's primal is unchanged and its tangent in y, k, dt and every
    float atmosphere field agrees with the dense operator's. The tangent passes through blocks of cond up to ~6e19,
    so (2) is a wiring check at 1e-3 (worst, both at dt 1e6: HD189 8.5e-5 `fast` / 8.1e-6 `ffi`, W39b 1.4e-7 /
    3.2e-13); a lost or wrong dA x reads O(1) and above. The primal is bitwise on the x86-64 CPU and measured
    bitwise on the GH200 too (0.0 in all 12 cases, both backends, every dt and pinning); off the CPU the primal bar is
    1e-9, roundoff amplified by the block conditioning with room to spare. On Apple Silicon XLA:CPU rounds the two
    orders apart on W39b-2025 (1.1e-11 to 2.6e-9; HD189 bitwise), so the bar there is 1e-8. dt 1e11 is not compared
    (the tangent is O(1)-conditioned there). Also run by the SNCHO child for W39b.
    """
    from vulcan3 import jax_step

    fast_mod.BACKEND = backend
    atm, net, y, k_arr = load_adj_state(fixture, cfg_name)
    floats = {
        f: v
        for f in jax_step.AtmStatic._fields
        if isinstance(v := getattr(atm, f), jax.Array) and jnp.issubdtype(v.dtype, jnp.floating)
    }
    rng = np.random.default_rng(0)

    def nudge(x):
        return x * 1e-3 * jnp.asarray(rng.standard_normal(jnp.shape(x)))

    pins = jnp.asarray(rng.random(y.shape) < 0.02)
    probe = y * jnp.asarray(rng.standard_normal(y.shape))
    solve0 = jax_step.solve_block_thomas_diag_offdiag
    try:
        # (1) the operator the step hands the solve, against its dense block
        calls = []

        def record(factors, rhs, **kw):
            calls.append((factors, kw["matvec"]))
            return solve0(factors, rhs, **kw)

        jax_step.solve_block_thomas_diag_offdiag = record
        dt = DTS[1]
        for fix in (None, pins):
            calls.clear()
            jax_step._ros2_stages(y, k_arr, jnp.float64(dt), atm, net, fix)
            factors, matvec = calls[0]
            got = matvec(probe)
            assert _rel(fast_mod._matvec(factors.diag, factors.sup_d, factors.sub_d, probe), got) < 1e-13
            if fix is not None:
                c0 = 1.0 / (jax_step._ROS2_GAMMA * dt)
                assert jnp.array_equal(got[fix], (c0 * probe)[fix])

        # (2) the step. The arrays go in as jit ARGUMENTS: closed over, XLA
        # folds the step at compile time and the folded tangent is garbage
        # (1e42 against 1e23 on the dense operator), a harness artifact.
        def stages(primals, tangents, fix):
            return jax.jvp(
                lambda a, b, t, af: jax_step._ros2_stages(a, b, t, atm._replace(**af), net, fix)[:2], primals, tangents
            )

        cases = []
        for fix in (jnp.zeros_like(pins), pins):
            for dt in DTS[:-1]:
                primals = (y, k_arr, jnp.float64(dt), floats)
                cases.append((primals, jax.tree_util.tree_map(nudge, primals), fix))
        jax_step.solve_block_thomas_diag_offdiag = solve0
        free = jax.jit(stages)
        got = [free(*c) for c in cases]  # traced now, on the matrix-free operator
        jax_step.solve_block_thomas_diag_offdiag = lambda factors, rhs, **_: solve0(factors, rhs)
        dense = jax.jit(lambda *c: stages(*c))  # traced after the patch: the dense operator
        if jax.default_backend() != "cpu":
            primal_bar = 1e-9
        elif sys.platform == "darwin" and platform.machine() == "arm64":
            primal_bar = 1e-8
        else:
            primal_bar = 0.0
        for c, (p_free, t_free) in zip(cases, got, strict=False):
            p_dense, t_dense = dense(*c)
            for a, b in zip(p_free, p_dense, strict=False):
                assert _rel(b, a) <= primal_bar, (float(c[0][2]), _rel(b, a))
            # The worst tangent gap measured is 1.4e-4 (HD189, dt 1e6, x86-64), and it grows with dt: the bar leaves a
            # factor of 7 and still catches a wrong operator.
            for a, b in zip(t_free, t_dense, strict=False):
                assert _rel(b, a) < 1e-3, (float(c[0][2]), bool(c[2].any()), _rel(b, a))
            # no "dt=" here: the W39b child counts check_real_blocks' rows by it
            print(
                f"matrix-free {cfg_name} {backend} at dt {float(c[0][2]):.0e}, pinned "
                f"{bool(c[2].any())}: primal {max(_rel(b, a) for a, b in zip(p_free, p_dense, strict=False)):.1e}, "
                f"tangent {max(_rel(b, a) for a, b in zip(t_free, t_dense, strict=False)):.2e}"
            )
    finally:
        jax_step.solve_block_thomas_diag_offdiag = solve0


@pytest.mark.slow
@pytest.mark.skipif(
    not (ROOT / "tests" / "data" / "adj_state_hd189.npz").exists(),
    reason="HD189 adjoint fixture missing",
)
def test_matrix_free_operator_matches_the_dense_one(fast):
    check_matrix_free("adj_state_hd189.npz", "HD189", fast.BACKEND)


@pytest.mark.parametrize(
    ("solver", "sides", "match"),
    [
        ("ffi", "3", "expected '1' \\(default\\) or '2'"),
        ("fast", "2", "set VULCAN3_SOLVER=ffi"),
        ("reference", "2", "set VULCAN3_SOLVER=ffi"),
    ],
)
def test_bt_sides_refuses_unknown_values_and_other_solvers(solver, sides, match, monkeypatch):
    monkeypatch.setenv("VULCAN3_SOLVER", solver)
    monkeypatch.setenv("VULCAN3_BT_SIDES", sides)
    with pytest.raises(ValueError, match=match):
        _settings.bt_sides()


def test_fast_is_the_default_solver():
    """With the switch unset, `jax_step` binds the `solver_fast` entry points."""
    if "VULCAN3_SOLVER" in os.environ:
        pytest.skip("VULCAN3_SOLVER is set: the default binding is not checked")
    from vulcan3 import jax_step

    assert jax_step.solve_block_thomas_diag_offdiag is fast_mod.solve
    assert jax_step.factor_block_thomas_diag_offdiag is fast_mod.factor


_FAKE_NVCC = """
import os, sys
if "--version" in sys.argv:
    print("Cuda compilation tools, " + os.environ["FAKE_NVCC_RELEASE"])
else:
    stamp = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("-DVULCAN_BT_SOURCE_HASH="))
    with open(sys.argv[sys.argv.index("-o") + 1], "w") as f:
        f.write("vulcan-bt-source-sha256:" + stamp)
"""


@pytest.mark.parametrize("change", [("NVCC_ARCH", "sm_80"), ("FAKE_NVCC_RELEASE", "V12.8.93")], ids=["arch", "nvcc"])
def test_cuda_build_stamp_covers_arch_and_nvcc(change, tmp_path, monkeypatch):
    """`build(cuda=True)` redoes a GPU library built for another arch or with another nvcc.

    The loader's check (the sources only: a GPU job's JAX process need not have nvcc) still accepts it. A
    stand-in nvcc writes the stamp it is given.
    """
    nvcc = tmp_path / "nvcc"
    nvcc.write_text(f"#!{sys.executable}" + _FAKE_NVCC)
    nvcc.chmod(0o755)
    monkeypatch.setattr(fast_mod, "_CUDA_LIB", tmp_path / fast_mod._CUDA_LIB.name)
    monkeypatch.setenv("NVCC", str(nvcc))
    monkeypatch.setenv("NVCC_ARCH", "sm_90")
    monkeypatch.setenv("FAKE_NVCC_RELEASE", "V12.6.77")
    built = [fast_mod.build(cuda=True).read_bytes()]
    monkeypatch.setenv(*change)
    built.append(fast_mod.build(cuda=True).read_bytes())
    assert built[0] != built[1]
    src_hash = fast_mod._source_hash(fast_mod._CSRC / "block_thomas_cuda.cu")
    assert all(fast_mod._HASH_TAG + src_hash.encode() in b for b in built)


_CHILD = r"""
import os, sys
os.environ["VULCAN3_ATOM_LIST"] = "H,O,C,N,S"
sides = @SIDES@
if sides == 2:  # read at import, as in a run
    os.environ.update(VULCAN3_SOLVER="ffi", VULCAN3_BT_SIDES="2")
repo = sys.argv[1]
sys.path.insert(0, os.path.join(repo, "tests"))
from test_solver_fast import check_matrix_free, check_real_blocks
import vulcan3.solver_fast as fast_mod
assert fast_mod.BT_SIDES == sides, fast_mod.BT_SIDES
backend = @BACKEND@
if backend == "ffi":
    assert fast_mod._on_cuda(), "the ffi child must run on the CUDA backend"
    fast_mod.build()
check_real_blocks("adj_state_w39b.npz", "W39b", backend)
check_matrix_free("adj_state_w39b.npz", "W39b", backend)
"""


@pytest.mark.slow
def test_fast_on_real_w39b_blocks(fast):
    from _helpers import run_child

    # `ffi` runs only on a CUDA host (the fixture), and its child on the same backend
    res = run_child(
        _CHILD.replace("@BACKEND@", repr(fast.BACKEND)).replace("@SIDES@", str(fast.BT_SIDES)),
        network="thermo/SNCHO_photo_network_2025.txt",
        label="solver_fast W39b",
        platforms=os.environ["JAX_PLATFORMS"] if fast.BACKEND == "ffi" else "cpu",
    )
    print(res.stdout)
    assert res.stdout.count("dt=") == len(DTS)


_FFI_REVERSE_CHILD = r"""
import jax
import jax.numpy as jnp
from vulcan3 import solver_fast as fast

ni, nz = 3, 4
diag = jnp.eye(ni)[None] * 4.0 * jnp.ones((nz, 1, 1))
sup = sub = jnp.ones((nz - 1, ni)) * 0.1
rhs = jnp.ones((nz, ni))

def solve(b):
    return fast.solve(fast.factor(diag, sup, sub), b)

assert fast.BACKEND == "ffi"
jax.jvp(solve, (rhs,), (rhs,))  # forward mode stays
try:
    jax.grad(lambda b: jnp.sum(solve(b)))(rhs)
except TypeError as e:
    assert "transpose_solve" in str(e), e
else:
    raise SystemExit("reverse mode through ffi was not refused")
"""


@pytest.mark.skipif(shutil.which("c++") is None, reason="the ffi CPU kernel needs a C++ compiler")
def test_ffi_refuses_reverse_mode():
    env = dict(os.environ, VULCAN3_SOLVER="ffi", JAX_PLATFORMS="cpu")
    env.pop("JAX_PLATFORM_NAME", None)  # a GPU job exports "gpu", which jax refuses once the platforms are CPU only
    res = subprocess.run(
        [sys.executable, "-c", _FFI_REVERSE_CHILD], capture_output=True, text=True, env=env, timeout=600, check=False
    )
    assert res.returncode == 0, res.stderr[-2000:]
