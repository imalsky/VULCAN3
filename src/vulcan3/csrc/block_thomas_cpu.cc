// CPU reference of the fused block-Thomas factor / solve (solver_fast.py,
// VULCAN3_SOLVER=ffi). Same math as solver.py, layer by layer:
//   factor:  A'_0 = A_0;  A'_j = A_j - (c_j b_{j-1}^T) .* inv(A'_{j-1});  pivoted LU of each A'_j
//   solve:   r'_0 = r_0;  r'_j = r_j - c_j .* (A'_{j-1}^{-1} r'_{j-1})
//            k_last = A'^{-1} r'_last;  k_j = A'_j^{-1} (r'_j - b_j .* k_{j+1})
// with b = sup_d (nz-1, ni), c = sub_d (nz-1, ni). Leading dimensions are a
// batch; in the solve the factors' leading dimensions broadcast against the
// rhs's (equal, or 1: one factorisation, a stack of right-hand sides). Plain
// O(nz ni^3) loops: this is the reference the GPU kernel is checked against,
// not a fast CPU solver. A zero pivot gives inf/nan like lax.linalg.lu, not an
// error. The two-sided pair (VULCAN3_BT_SIDES=2) runs the same recurrences
// from both ends toward bt_meeting_layer, as the CUDA twin does.
// Build: python -m vulcan3.solver_fast
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "block_thomas_common.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

using namespace vulcan_bt;

// In-place partial-pivot LU of an n x n row-major block. perm[i] = source row
// of permuted row i (lax.linalg.lu's convention: x = b[perm]).
void lu_inplace(double* a, int32_t* perm, int n) {
  for (int i = 0; i < n; ++i) perm[i] = i;
  for (int k = 0; k < n; ++k) {
    int p = k;
    double best = std::fabs(a[k * n + k]);
    for (int i = k + 1; i < n; ++i) {
      const double v = std::fabs(a[i * n + k]);
      if (v > best) {
        best = v;
        p = i;
      }
    }
    if (p != k) {
      for (int j = 0; j < n; ++j) std::swap(a[k * n + j], a[p * n + j]);
      std::swap(perm[k], perm[p]);
    }
    const double piv = a[k * n + k];
    for (int i = k + 1; i < n; ++i) {
      const double l = (a[i * n + k] /= piv);
      for (int j = k + 1; j < n; ++j) a[i * n + j] -= l * a[k * n + j];
    }
  }
}

// x <- A^{-1} b from the block's LU and perm. b may alias x: b is consumed
// into tmp before x is written.
void lu_solve(const double* lu, const int32_t* perm, int n, const double* b, double* x, double* tmp) {
  for (int i = 0; i < n; ++i) tmp[i] = b[perm[i]];
  for (int i = 0; i < n; ++i) {
    double s = tmp[i];
    for (int j = 0; j < i; ++j) s -= lu[i * n + j] * tmp[j];
    tmp[i] = s;
  }
  for (int i = n - 1; i >= 0; --i) {
    double s = tmp[i];
    for (int j = i + 1; j < n; ++j) s -= lu[i * n + j] * x[j];
    x[i] = s / lu[i * n + i];
  }
}

// Scratch of one call.
struct Work {
  explicit Work(int ni) : inv(static_cast<size_t>(ni) * ni), e(ni), col(ni), t(ni), tmp(ni), r_mid(ni) {}
  std::vector<double> inv, e, col, t, tmp, r_mid;
};

// Coupling of layer j to the layer before it in a sweep of direction `step`:
// top-down (+1) row factor sub[j - 1] and column factor sup[j - 1], bottom-up
// (-1) sup[j] and sub[j].
int coupling(int j, int step) { return (step > 0) ? j - 1 : j; }

// Eliminates layers j0, j0 + step, ... toward `last`: the LU of each layer
// before it into L and P, and A'_last = base - (r c^T) .* inv(A'_before) left
// unfactored in L[last], base D[last], or what L[last] holds when `onto_l`.
void eliminate(const double* D, const double* S, const double* C, double* L, int32_t* P, int ni, int j0, int last,
               bool onto_l, Work& w) {
  const int64_t blk = static_cast<int64_t>(ni) * ni;
  const int step = (last > j0) ? 1 : -1;
  for (int64_t i = 0; i < blk; ++i) L[j0 * blk + i] = D[j0 * blk + i];
  for (int j = j0 + step; j != last + step; j += step) {
    const int p = j - step;
    const double* r = ((step > 0) ? C : S) + coupling(j, step) * ni;
    const double* c = ((step > 0) ? S : C) + coupling(j, step) * ni;
    lu_inplace(L + p * blk, P + p * ni, ni);
    for (int s = 0; s < ni; ++s) {  // inv(A'_before) column by column
      for (int i = 0; i < ni; ++i) w.e[i] = (i == s) ? 1.0 : 0.0;
      lu_solve(L + p * blk, P + p * ni, ni, w.e.data(), w.col.data(), w.tmp.data());
      for (int i = 0; i < ni; ++i) w.inv[i * ni + s] = w.col[i];
    }
    const double* base = (j == last && onto_l) ? L + j * blk : D + j * blk;
    double* Lj = L + j * blk;
    for (int i = 0; i < ni; ++i)
      for (int s = 0; s < ni; ++s) Lj[i * ni + s] = base[i * ni + s] - (r[i] * c[s]) * w.inv[i * ni + s];
  }
}

// r'_j = base_j - k .* (A'^{-1} r') of the layer before, for the layers after j0
// up to `last`, k the coupling; base_j = R[j], or `last_base` for `last` when
// given. X[j0] = R[j0].
void forward(const double* L, const int32_t* P, const double* S, const double* C, const double* R, double* X, int ni,
             int j0, int last, const double* last_base, Work& w) {
  const int64_t blk = static_cast<int64_t>(ni) * ni;
  const int step = (last > j0) ? 1 : -1;
  for (int i = 0; i < ni; ++i) X[j0 * ni + i] = R[j0 * ni + i];  // X holds r' during the forward sweep
  for (int j = j0 + step; j != last + step; j += step) {
    const int p = j - step;
    const double* k = ((step > 0) ? C : S) + coupling(j, step) * ni;
    const double* base = (j == last && last_base != nullptr) ? last_base : R + j * ni;
    lu_solve(L + p * blk, P + p * ni, ni, X + p * ni, w.t.data(), w.tmp.data());
    for (int i = 0; i < ni; ++i) X[j * ni + i] = base[i] - k[i] * w.t[i];
  }
}

// x_j = A'_j^{-1} (r'_j - k .* x of the layer before), for the layers after j0
// (already solved) up to `last`, k the coupling.
void backward(const double* L, const int32_t* P, const double* S, const double* C, double* X, int ni, int j0, int last,
              Work& w) {
  const int64_t blk = static_cast<int64_t>(ni) * ni;
  const int step = (last > j0) ? 1 : -1;
  for (int j = j0 + step; j != last + step; j += step) {
    const double* k = ((step > 0) ? C : S) + coupling(j, step) * ni;
    for (int i = 0; i < ni; ++i) w.t[i] = X[j * ni + i] - k[i] * X[(j - step) * ni + i];
    lu_solve(L + j * blk, P + j * ni, ni, w.t.data(), X + j * ni, w.tmp.data());
  }
}

// One-sided: top-down to layer nz - 1. Two-sided: top-down to the meeting layer
// and bottom-up onto it, which takes both Schur terms, (D_mid - T_top) - T_bot.
ffi::Error factor(ffi::Buffer<ffi::F64> diag, ffi::Buffer<ffi::F64> sup, ffi::Buffer<ffi::F64> sub,
                  ffi::ResultBuffer<ffi::F64> lu, ffi::ResultBuffer<ffi::S32> perm, bool two_sided) {
  BtShape shape;
  ffi::Error err = bt_check_factor(diag, sup, sub, *lu, *perm, &shape);
  if (err.failure()) return err;
  const int nz = shape.nz, ni = shape.ni;
  const int64_t batch = shape.batch;
  if (batch == 0 || ni == 0) return ffi::Error::Success();
  const int64_t blk = static_cast<int64_t>(ni) * ni;
  const int mid = two_sided ? bt_meeting_layer(nz) : nz - 1;
  Work w(ni);
  for (int64_t b = 0; b < batch; ++b) {
    const double* D = diag.typed_data() + b * nz * blk;
    const double* S = sup.typed_data() + b * (nz - 1) * ni;
    const double* C = sub.typed_data() + b * (nz - 1) * ni;
    double* L = lu->typed_data() + b * nz * blk;
    int32_t* P = perm->typed_data() + b * nz * ni;
    eliminate(D, S, C, L, P, ni, 0, mid, false, w);
    if (mid < nz - 1) eliminate(D, S, C, L, P, ni, nz - 1, mid, true, w);
    lu_inplace(L + mid * blk, P + mid * ni, ni);
  }
  return ffi::Error::Success();
}

// One-sided: forward to layer nz - 1, then back to 0. Two-sided: both halves
// forward onto the meeting layer, r'_mid = (r_mid - T_top) - T_bot, then back
// out from it.
ffi::Error solve(ffi::Buffer<ffi::F64> lu, ffi::Buffer<ffi::S32> perm, ffi::Buffer<ffi::F64> sup,
                 ffi::Buffer<ffi::F64> sub, ffi::Buffer<ffi::F64> rhs, ffi::ResultBuffer<ffi::F64> x, bool two_sided) {
  BtShape shape;
  BtBcast s;
  ffi::Error err = bt_check_solve(lu, perm, sup, sub, rhs, *x, &shape, &s);
  if (err.failure()) return err;
  const int nz = shape.nz, ni = shape.ni;
  const int64_t batch = shape.batch;
  if (batch == 0 || ni == 0) return ffi::Error::Success();
  const int64_t blk = static_cast<int64_t>(ni) * ni;
  const int64_t band = static_cast<int64_t>(nz - 1) * ni;
  const int mid = two_sided ? bt_meeting_layer(nz) : nz - 1;
  Work w(ni);
  for (int64_t b = 0; b < batch; ++b) {
    const double* L = lu.typed_data() + bt_index(b, s, kBtLu) * nz * blk;
    const int32_t* P = perm.typed_data() + bt_index(b, s, kBtPerm) * nz * ni;
    const double* S = sup.typed_data() + bt_index(b, s, kBtSup) * band;
    const double* C = sub.typed_data() + bt_index(b, s, kBtSub) * band;
    const double* R = rhs.typed_data() + b * nz * ni;
    double* X = x->typed_data() + b * nz * ni;
    forward(L, P, S, C, R, X, ni, 0, mid, nullptr, w);
    if (mid < nz - 1) {
      for (int i = 0; i < ni; ++i) w.r_mid[i] = X[mid * ni + i];
      forward(L, P, S, C, R, X, ni, nz - 1, mid, w.r_mid.data(), w);
    }
    lu_solve(L + mid * blk, P + mid * ni, ni, X + mid * ni, X + mid * ni, w.tmp.data());
    backward(L, P, S, C, X, ni, mid, 0, w);
    backward(L, P, S, C, X, ni, mid, nz - 1, w);
  }
  return ffi::Error::Success();
}

ffi::Error FactorImpl(ffi::Buffer<ffi::F64> diag, ffi::Buffer<ffi::F64> sup, ffi::Buffer<ffi::F64> sub,
                      ffi::ResultBuffer<ffi::F64> lu, ffi::ResultBuffer<ffi::S32> perm) {
  return factor(diag, sup, sub, lu, perm, false);
}

ffi::Error SolveImpl(ffi::Buffer<ffi::F64> lu, ffi::Buffer<ffi::S32> perm, ffi::Buffer<ffi::F64> sup,
                     ffi::Buffer<ffi::F64> sub, ffi::Buffer<ffi::F64> rhs, ffi::ResultBuffer<ffi::F64> x) {
  return solve(lu, perm, sup, sub, rhs, x, false);
}

// The two-sided pair takes the CUDA twin's scratch outputs (term, work) and
// leaves them unwritten.
ffi::Error Factor2Impl(ffi::Buffer<ffi::F64> diag, ffi::Buffer<ffi::F64> sup, ffi::Buffer<ffi::F64> sub,
                       ffi::ResultBuffer<ffi::F64> lu, ffi::ResultBuffer<ffi::S32> perm,
                       ffi::ResultBuffer<ffi::F64> /*term*/) {
  return factor(diag, sup, sub, lu, perm, true);
}

ffi::Error Solve2Impl(ffi::Buffer<ffi::F64> lu, ffi::Buffer<ffi::S32> perm, ffi::Buffer<ffi::F64> sup,
                      ffi::Buffer<ffi::F64> sub, ffi::Buffer<ffi::F64> rhs, ffi::ResultBuffer<ffi::F64> x,
                      ffi::ResultBuffer<ffi::F64> /*work*/) {
  return solve(lu, perm, sup, sub, rhs, x, true);
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(VulcanBtFactor, FactorImpl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(VulcanBtSolve, SolveImpl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(VulcanBtFactor2, Factor2Impl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(VulcanBtSolve2, Solve2Impl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>());
