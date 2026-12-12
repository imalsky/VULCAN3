// size-limit-ok: the host handlers and the kernels share one translation unit; a split is a build change for the GPU
// host.
//
// CUDA twin of block_thomas_cpu.cc (VULCAN3_SOLVER=ffi on a GPU): the same block-Thomas factor and solve on [..., nz,
// ni, ni] blocks, with the same perm convention (perm[i] = source row of permuted row i). One thread block per batch
// element, the whole nz sweep inside the kernel. A zero pivot gives inf/nan like lax.linalg.lu, not an error. Build:
// python -m vulcan3.solver_fast --cuda. It takes sm_80+ and ni <= 96; solver_fast refuses a wider network before any
// launch (VULCAN3_SOLVER=fast takes any ni), and both handlers refuse it too.
//
// The factor, bt_gj_factor_kernel, holds each block in registers (ni <=
// kGjMaxNi = 96) and runs one exchange-form Gauss-Jordan sweep per layer: on
// the rows not yet pivoted its operations are the partial-pivot LU's, so it
// gives the CPU kernel's lu (partial-pivot row order) and perm, and the same
// sweep leaves inv(A'_j) for the next layer's Schur update, where the CPU
// kernel substitutes on the LU; beyond layer 0 the two differ by roundoff. The
// pivot step is on the kernel's critical path, so it reduces the warp's
// candidates with three REDUX operations (bt_warp_argmax) and takes the
// multipliers v / piv as products with the IEEE 1 / piv and two FMA
// corrections (bt_div_by_rcp), dividing only outside that sequence's range:
// the same winner and the same IEEE quotients as shuffle rounds and divisions.
//
// The solve launches 2 ni threads rounded up to a warp. It has two variants
// with bitwise equal results: two ni x ni double blocks of shared memory plus
// O(ni) (about 125 KB at ni = 89), or one (about 63 KB), which fits more blocks
// on an SM. A call takes two buffers when they fit the device and need no more
// waves than one (bt_choose); VULCAN3_BT_BUFFERS=1 or 2 forces a variant.
// Shared memory is opted in to the device maximum. The solve keeps each lane's
// substitution rows in registers and stages each layer's LU in shared memory
// with cp.async (bt_load_block), every thread's copies in flight at once.
//
// The two-sided pair (VulcanBtFactor2Cuda, VulcanBtSolve2Cuda; VULCAN3_BT_SIDES=2)
// runs the same sweeps from both ends at once, two blocks per batch element,
// toward the middle layer (bt_meeting_layer), so a lane's serial chain is half
// as long: a factor launch for the halves and one for the middle layer, a solve
// launch for the forward sweeps and one for the middle layer and the back
// substitutions. Its lu and perm keep the one-sided layout, the top half bit
// for bit, and are valid only for the two-sided solve.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "block_thomas_cuda.cu needs sm_80 or newer (REDUX, cp.async); set NVCC_ARCH"
#endif
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>

#include "block_thomas_common.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

using namespace vulcan_bt;

constexpr int kWarpSize = 32;
constexpr int kLaneMask = kWarpSize - 1;
constexpr unsigned kFullMask = 0xffffffffu;                         // every lane of a warp
constexpr int64_t kMaxGridX = std::numeric_limits<int32_t>::max();  // CUDA gridDim.x limit
// Rows per lane the solve's substitution holds in registers: ni <= kMaxNb
// kWarpSize = 96, the factor's kGjMaxNi. The solve kernel is compiled for
// every NB up to kMaxNb and launched with NB = ceil(ni / kWarpSize).
constexpr int kMaxNb = 3;
// Minimum resident blocks per SM in the NB solve kernel's __launch_bounds__
// (its maximum is 2 NB warps, the most threads bt_threads gives that NB). They
// hold NB 1-3 at 68-80 registers on sm_89 and sm_90 without spills, so the NB 3
// class (ni 65-96) keeps the 3 blocks per SM shared memory allows at ni 89 on
// sm_90.
constexpr int kSolveMinBlocks[kMaxNb + 1] = {0, 12, 6, 4};

// The Gauss-Jordan factor holds a kGjMaxNi x kGjMaxNi tile (the block, zero
// padded) in registers: thread (warp w, lane l) owns rows l + kWarpSize a
// (a < kGjRowSlots) and columns w + kGjWarps c (c < kGjColSlots). A column
// belongs to one warp, so the pivot search is shuffles only, and every warp
// holds every row, so each reads the pivot row from its own lane.
constexpr int kGjWarps = 8;
constexpr int kGjThreads = kGjWarps * kWarpSize;
constexpr int kGjRowSlots = 3;
constexpr int kGjColSlots = 12;
constexpr int kGjMaxNi = kWarpSize * kGjRowSlots;  // 96
static_assert(kGjWarps * kGjColSlots == kGjMaxNi, "the warps' columns must cover the tile");
static_assert(kMaxNb * kWarpSize == kGjMaxNi, "the solve takes the blocks the factor takes");
static_assert((kGjWarps & (kGjWarps - 1)) == 0, "column ownership is a power-of-two modulus");
static_assert(kGjColSlots % 2 == 0, "the pivot-row copy is read as double2");
// __launch_bounds__ minimum blocks per SM: two 256-thread blocks cap the
// kernel at 128 registers, which hold the 36-double tile without spills on
// sm_90 (and two blocks' shared memory fit at ni 96).
constexpr int kGjMinBlocks = 2;
// Pivot data of steps k - 1 (the deferred update), k and k + 1 (the
// lookahead) is live at once, so it rotates through three buffers.
constexpr int kGjPivotBufs = 3;
// A pivot candidate's key is (position << kGjRowBits) | row, so the smallest
// position wins a tie.
constexpr int kGjRowBits = 8;
static_assert(kGjMaxNi <= (1 << kGjRowBits), "rows must fit the pivot key");
constexpr int kGjNoKey = std::numeric_limits<int>::max();  // loses every tie
// Doubles of the next layer's diagonal block one thread prefetches to L2 per
// stride: 128 B, one L2 line.
constexpr int kGjPrefetchDoubles = 16;
// Shared memory of the Gauss-Jordan factor in doubles from the base: the
// pivot data at fixed offsets, then S (ni^2), which collects the LU in
// original-row order during the sweep and then holds inv(A'_j). The ints are
// the pivot row per buffer (padded to an even count), sperm and spos.
constexpr int kGjOffRowbuf = kGjPivotBufs * kGjMaxNi;              // after f
constexpr int kGjOffInfo = kGjOffRowbuf + kGjWarps * kGjColSlots;  // after rowbuf
constexpr int kGjOffInt = kGjOffInfo + 2 * kGjPivotBufs;           // after pinfo
constexpr int kGjProwInts = kGjPivotBufs + 1;
constexpr int kGjIntDoubles = (kGjProwInts + 2 * kGjMaxNi + 1) / 2;
constexpr int kGjOffS = (kGjOffInt + kGjIntDoubles + 1) / 2 * 2;  // 16-byte aligned
static_assert(kGjOffRowbuf % 2 == 0, "rowbuf is read as double2");
// Range of bt_div_by_rcp: |piv| within [2^-1000, 2^1000] (a normal reciprocal),
// |a| at least and |a y| within 2^+-960 (normal products, exact residuals).
// The solve (bt_lu_solve_warp0) multiplies by 1 / piv only in the piv range.
constexpr double kGjRcpPivMin = 0x1p-1000, kGjRcpPivMax = 0x1p1000;
constexpr double kGjRcpQuotMin = 0x1p-960, kGjRcpQuotMax = 0x1p960;

// x <- A^{-1} b from one block's LU, run by all lanes of warp 0 and no other
// warp. On entry the shared vector tmp holds b[perm], visible to warp 0; tmp is
// not written, and x (shared or global) must not overlap it. Lane l owns the
// rows r with r % kWarpSize == l and keeps them in registers, t[q] for row
// l + q kWarpSize (NB >= ceil(ni / kWarpSize) slots, indexed only by unrolled
// constants so they stay in registers), with the reciprocals of their U
// diagonal, taken up front and off the back substitution's serial chain; the
// only cross-lane traffic is the __shfl_sync broadcast of each finished x_i
// (uniform outer loops, no early return). No block barrier: the other warps
// prefetch meanwhile. The forward substitution applies the CPU lu_solve's
// subtractions in its order, the back substitution in reverse order, and
// x_i = t_i * (1 / u_ii) rounds twice where the CPU's t_i / u_ii rounds once.
// When any lane's |u_ii| is outside [2^-1000, 2^1000] (kGjRcpPiv*: zero,
// infinite and NaN pivots included, and those whose reciprocal overflows or
// is subnormal) the warp takes x_i = t_i / u_ii for every row, as the CPU
// does; a zero pivot gives inf/nan.
template <int NB>
__device__ void bt_lu_solve_warp0(const double* lu, int ni, const double* tmp, double* x, int lane) {
  double t[NB], rd[NB];
  bool fast = true;
#pragma unroll
  for (int q = 0; q < NB; ++q) {
    const int r = lane + kWarpSize * q;
    const double u = (r < ni) ? lu[r * ni + r] : 1.0;
    t[q] = (r < ni) ? tmp[r] : 0.0;
    rd[q] = (r < ni) ? 1.0 / u : 0.0;
    fast = fast && fabs(u) >= kGjRcpPivMin && fabs(u) <= kGjRcpPivMax;  // false for 0, inf, NaN
  }
  fast = __all_sync(kFullMask, fast);
  // Row i sits in slot i / kWarpSize of lane i % kWarpSize. The loops over that
  // slot are unrolled, so every index into t is a constant; a row below i is
  // in a slot >= i's, a row above in a slot <= i's.
#pragma unroll
  for (int qi = 0; qi < NB; ++qi) {  // unit-lower L: row i is final
    for (int i = kWarpSize * qi; i < min(ni, kWarpSize * (qi + 1)); ++i) {
      const double xi = __shfl_sync(kFullMask, t[qi], i & kLaneMask);
#pragma unroll
      for (int q = qi; q < NB; ++q) {
        const int r = lane + kWarpSize * q;
        if (r > i && r < ni) t[q] -= lu[r * ni + i] * xi;
      }
    }
  }
#pragma unroll
  for (int qi = NB - 1; qi >= 0; --qi) {  // upper U
    for (int i = min(ni, kWarpSize * (qi + 1)) - 1; i >= kWarpSize * qi; --i) {
      double xi = 0.0;
      if (lane == (i & kLaneMask)) {
        xi = fast ? t[qi] * rd[qi] : t[qi] / lu[i * ni + i];
        x[i] = xi;
      }
      xi = __shfl_sync(kFullMask, xi, i & kLaneMask);
#pragma unroll
      for (int q = 0; q <= qi; ++q) {
        const int r = lane + kWarpSize * q;
        if (r < i) t[q] -= lu[r * ni + i] * xi;
      }
    }
  }
}

// The Gauss-Jordan factor's shared memory (layout at kGjOff*).
struct BtGjSmem {
  double* f;       // kGjPivotBufs x kGjMaxNi multipliers: f[buf * kGjMaxNi + row]
  double* rowbuf;  // kGjWarps x kGjColSlots: each warp's copy of the pivot row
  double* pinfo;   // (piv, 1 / piv) per buffer
  int* prow;       // pivot row per buffer
  int* sperm;      // position -> original row (the partial-pivot perm)
  int* spos;       // original row -> position
  double* S;       // ni^2
};

__device__ __forceinline__ BtGjSmem bt_gj_carve(double* base) {
  BtGjSmem m;
  m.f = base;
  m.rowbuf = base + kGjOffRowbuf;
  m.pinfo = base + kGjOffInfo;
  m.prow = reinterpret_cast<int*>(base + kGjOffInt);
  m.sperm = m.prow + kGjProwInts;
  m.spos = m.sperm + kGjMaxNi;
  m.S = base + kGjOffS;
  return m;
}

__device__ __forceinline__ void bt_prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// v[i] for a run-time i, by selects, so v stays in registers.
template <int N>
__device__ __forceinline__ double bt_pick(const double (&v)[N], int i) {
  double x = v[0];
#pragma unroll
  for (int q = 1; q < N; ++q)
    if (q == i) x = v[q];
  return x;
}

// The warp's best pivot candidate (largest best_abs, then smallest best_key),
// left in every lane. best_abs is -1 (no candidate, or a NaN) or |a| >= 0, so
// its bits plus one order the candidates as the doubles do: three REDUX
// operations take the largest image and the smallest key among its holders,
// the winner of five xor-shuffle rounds in about 150 cycles instead of about
// 390 on a GH200, on the pivot chain.
__device__ __forceinline__ void bt_warp_argmax(double& best_abs, double& best_val, int& best_key) {
  const unsigned long long img =
      (best_abs < 0.0) ? 0ull : static_cast<unsigned long long>(__double_as_longlong(best_abs)) + 1ull;
  const unsigned hi = static_cast<unsigned>(img >> 32), lo = static_cast<unsigned>(img);
  const unsigned max_hi = __reduce_max_sync(kFullMask, hi);
  const unsigned max_lo = __reduce_max_sync(kFullMask, hi == max_hi ? lo : 0u);
  const int key = __reduce_min_sync(kFullMask, (hi == max_hi && lo == max_lo) ? best_key : kGjNoKey);
  const int src = key & kLaneMask;  // a key's row is lane + kWarpSize r: its lane holds it as its best
  best_abs = __shfl_sync(kFullMask, best_abs, src);
  best_val = __shfl_sync(kFullMask, best_val, src);
  best_key = key;
}

// a / b from y = 1 / b (IEEE): q0 = a y and two FMA corrections with the
// exact residual a - b q. y correctly rounded leaves q1 within an ulp of a / b
// and the second correction rounds it correctly (Markstein), so the result is
// the IEEE quotient as long as nothing over- or underflows. `ok` says so: a = 0
// (q0 is then the signed zero a / b gives), or |a| and |q0| within the
// kGjRcpQuot range; the caller checks |b|. Five dependent FP64 operations,
// where a division is a longer sequence with a slow-path branch.
__device__ __forceinline__ double bt_div_by_rcp(double a, double b, double y, bool& ok) {
  const double q0 = a * y;
  const double r0 = fma(-q0, b, a);
  const double q1 = fma(r0, y, q0);
  const double r1 = fma(-q1, b, a);
  const double q2 = fma(r1, y, q1);
  const double aa = fabs(a), aq = fabs(q0);
  ok = (a == 0.0) || (aa >= kGjRcpQuotMin && aq >= kGjRcpQuotMin && aq <= kGjRcpQuotMax);
  return (a == 0.0) ? q0 : q2;
}

// Run by the whole warp that owns column kk; v holds column kk of the lane's
// rows, updated through step kk - 1. Chooses pivot kk with the CPU lu_inplace's
// rule (a row at a later position wins only on a strictly larger |a| than the
// row at position kk, the earliest position wins a tie, a NaN never wins), then
// publishes it in buffer nb: f (v / piv, the LU's multiplier; 0 for the pivot
// row and the padding), the pivot row and (piv, 1 / piv). The multipliers are
// bt_div_by_rcp's corrected products with the IEEE 1 / piv, bitwise v / piv;
// when any lane's operands leave its range (|piv| beyond about 2^+-1000, a
// zero, infinite or NaN pivot, |v| or |v / piv| beyond about 2^+-960) the warp
// divides instead. The L entries of column kk and the U diagonal go to S in
// original-row order, the position swap to sperm and spos.
__device__ __forceinline__ void bt_gj_pivot(const double (&v)[kGjRowSlots], int kk, int nb, int ni, int lane,
                                            const BtGjSmem& m) {
  int pos[kGjRowSlots];
  double best_abs = -1.0, best_val = 0.0;
  int best_key = kGjNoKey;
#pragma unroll
  for (int r = 0; r < kGjRowSlots; ++r) {
    const int row = lane + kWarpSize * r;
    pos[r] = (row < ni) ? m.spos[row] : -1;
    if (pos[r] > kk) {
      const double av = fabs(v[r]);
      const double cand = (av == av) ? av : -1.0;  // NaN never wins
      const int key = (pos[r] << kGjRowBits) | row;
      if (cand > best_abs || (cand == best_abs && key < best_key)) {
        best_abs = cand;
        best_val = v[r];
        best_key = key;
      }
    }
  }
  bt_warp_argmax(best_abs, best_val, best_key);
  const int rowk = m.sperm[kk];  // the row at position kk
  const double akk = __shfl_sync(kFullMask, bt_pick(v, rowk / kWarpSize), rowk & kLaneMask);
  const bool swap = best_abs > fabs(akk);  // -1 and NaN never beat |akk|
  const int ppos = swap ? (best_key >> kGjRowBits) : kk;
  const int prow = swap ? (best_key & ((1 << kGjRowBits) - 1)) : rowk;
  const double piv = swap ? best_val : akk;
  const double rpiv = 1.0 / piv;
  bool fast = fabs(piv) >= kGjRcpPivMin && fabs(piv) <= kGjRcpPivMax;  // false for 0, inf, NaN
  double f[kGjRowSlots];
#pragma unroll
  for (int r = 0; r < kGjRowSlots; ++r) {
    const int row = lane + kWarpSize * r;
    bool ok = true;
    f[r] = (row < ni && row != prow) ? bt_div_by_rcp(v[r], piv, rpiv, ok) : 0.0;
    fast = fast && ok;
  }
  if (!__all_sync(kFullMask, fast)) {  // outside the corrected range: IEEE divisions
#pragma unroll
    for (int r = 0; r < kGjRowSlots; ++r) {
      const int row = lane + kWarpSize * r;
      f[r] = (row < ni && row != prow) ? v[r] / piv : 0.0;
    }
  }
#pragma unroll
  for (int r = 0; r < kGjRowSlots; ++r) {
    const int row = lane + kWarpSize * r;
    m.f[nb * kGjMaxNi + row] = f[r];
    if (pos[r] >= kk && row != prow) m.S[row * ni + kk] = f[r];  // L, original row order
  }
  __syncwarp();  // every lane's sperm and spos reads before lane 0's swap
  if (lane == 0) {
    m.S[prow * ni + kk] = piv;  // U diagonal
    m.prow[nb] = prow;
    m.pinfo[2 * nb] = piv;
    m.pinfo[2 * nb + 1] = rpiv;
    if (swap) {
      m.sperm[kk] = prow;
      m.sperm[ppos] = rowk;
      m.spos[prow] = kk;
      m.spos[rowk] = ppos;
    }
  }
}

// Exchange update of step `step` (pivot data in buffer nb) on the warp's tile:
// the pivot row's lane publishes the row's values through step - 1 to rowbuf
// and its U entries (columns > step) to S; then a_ij -= f_i a_pj, the pivot
// row is scaled by -1 / piv, and the owner of column `step` sets that column
// to f, with 1 / piv in the pivot row. f is 0 in the pivot row, so the update
// leaves it for the scale.
// size-limit-ok: one Gauss-Jordan step per warp; notes "Do not retry" lists kernel restructurings
__device__ __forceinline__ void bt_gj_update(double (&a)[kGjRowSlots][kGjColSlots], int step, int nb, int ni, int lane,
                                             int warp, const BtGjSmem& m) {
  const int prow = m.prow[nb];
  const double rcp = m.pinfo[2 * nb + 1];
  const int pl = prow & kLaneMask, pr = prow / kWarpSize;
  double f[kGjRowSlots];
#pragma unroll
  for (int r = 0; r < kGjRowSlots; ++r) f[r] = m.f[nb * kGjMaxNi + lane + kWarpSize * r];
  double* rb = m.rowbuf + warp * kGjColSlots;
  if (lane == pl) {
#pragma unroll
    for (int c = 0; c < kGjColSlots; ++c) {
      double x = a[0][c];
#pragma unroll
      for (int q = 1; q < kGjRowSlots; ++q)
        if (q == pr) x = a[q][c];
      rb[c] = x;
      const int col = warp + kGjWarps * c;
      if (col > step && col < ni) m.S[prow * ni + col] = x;  // U row of `step`
    }
  }
  __syncwarp();
  const double2* rb2 = reinterpret_cast<const double2*>(rb);
#pragma unroll
  for (int c2 = 0; c2 < kGjColSlots / 2; ++c2) {
    const double2 rv = rb2[c2];
#pragma unroll
    for (int r = 0; r < kGjRowSlots; ++r) {
      a[r][2 * c2] = fma(-f[r], rv.x, a[r][2 * c2]);
      a[r][2 * c2 + 1] = fma(-f[r], rv.y, a[r][2 * c2 + 1]);
    }
  }
  if (lane == pl) {
#pragma unroll
    for (int r = 0; r < kGjRowSlots; ++r)
      if (r == pr)
#pragma unroll
        for (int c = 0; c < kGjColSlots; ++c) a[r][c] = -(a[r][c] * rcp);
  }
  if (warp == step % kGjWarps) {
    const int ck = step / kGjWarps;
#pragma unroll
    for (int c = 0; c < kGjColSlots; ++c)
      if (c == ck)
#pragma unroll
        for (int r = 0; r < kGjRowSlots; ++r) a[r][c] = (lane + kWarpSize * r == prow) ? rcp : f[r];
  }
  __syncwarp();  // rowbuf is reused by the next update of this phase
}

// One layer's Gauss-Jordan sweep on the tile a, which holds A'_j: pivot k with
// pivot (p, k) is f_i = a_ik / a_pk, a_ij -= f_i a_pj (i != p, j != k),
// a_ik = f_i, a_pj = -a_pj (1 / a_pk), a_pk = 1 / a_pk. On the rows not yet
// pivoted that is the partial-pivot LU's trailing update (the CPU kernel's
// pivots and tie rule, f by IEEE division, the update an fma), so L and U are
// read off the published pivot rows and multipliers into S (original-row
// order), the perm into sperm and spos; after all ni pivots the tile holds
// inv(A'_j) with inv[pos(r)][sperm(c)] = a_rc. Lookahead: the owner of column
// k + 1 updates that column first, picks pivot k + 1 and publishes it while the
// other warps run update k, and defers its own update k to the next phase, off
// the pivot chain, so each pivot costs one block barrier.
__device__ __forceinline__ void bt_gj_sweep(double (&a)[kGjRowSlots][kGjColSlots], int ni, int tid, int lane, int warp,
                                            const BtGjSmem& m) {
  for (int i = tid; i < kGjMaxNi; i += kGjThreads) {
    m.sperm[i] = i;
    m.spos[i] = i;
  }
  __syncthreads();
  if (warp == 0) {
    double v[kGjRowSlots];
#pragma unroll
    for (int r = 0; r < kGjRowSlots; ++r) v[r] = a[r][0];
    bt_gj_pivot(v, 0, 0, ni, lane, m);
  }
  __syncthreads();

  for (int k = 0, buf = 0; k < ni; ++k, buf = (buf == kGjPivotBufs - 1) ? 0 : buf + 1) {
    const int kn = k + 1, nbuf = (buf == kGjPivotBufs - 1) ? 0 : buf + 1;
    const int pbuf = (buf == 0) ? kGjPivotBufs - 1 : buf - 1;
    // the owner of column k ran pivot k's lookahead last phase and deferred
    // its update k - 1 to now
    if (k > 0 && warp == k % kGjWarps) bt_gj_update(a, k - 1, pbuf, ni, lane, warp, m);
    if (kn < ni && warp == kn % kGjWarps) {  // lookahead: column kn after update k
      const int prow = m.prow[buf];
      const double rcp = m.pinfo[2 * buf + 1];
      const int pl = prow & kLaneMask, pr = prow / kWarpSize;
      const int cn = kn / kGjWarps;
      double x[kGjRowSlots];
#pragma unroll
      for (int r = 0; r < kGjRowSlots; ++r) {
        x[r] = a[r][0];
#pragma unroll
        for (int c = 1; c < kGjColSlots; ++c)
          if (c == cn) x[r] = a[r][c];
      }
      const double rv = __shfl_sync(kFullMask, bt_pick(x, pr), pl);  // pivot row, column kn
      double v[kGjRowSlots];
#pragma unroll
      for (int r = 0; r < kGjRowSlots; ++r) {
        const double f = m.f[buf * kGjMaxNi + lane + kWarpSize * r];
        // the arithmetic bt_gj_update applies to this element
        v[r] = (lane + kWarpSize * r == prow) ? -(fma(-f, rv, x[r]) * rcp) : fma(-f, rv, x[r]);
      }
      bt_gj_pivot(v, kn, nbuf, ni, lane, m);
    } else {
      bt_gj_update(a, k, buf, ni, lane, warp, m);
    }
    __syncthreads();
  }
}

// The swept layer's LU in partial-pivot row order (row i of lu = original row
// sperm[i]) into Lj and its perm into Pj. The caller barriers.
__device__ __forceinline__ void bt_gj_store(double* Lj, int32_t* Pj, int ni, int tid, const BtGjSmem& m) {
  const int blk = ni * ni;
  for (int e = tid; e < blk; e += kGjThreads) {
    const int i = e / ni, c = e - i * ni;
    Lj[e] = m.S[m.sperm[i] * ni + c];
  }
  for (int i = tid; i < ni; i += kGjThreads) Pj[i] = m.sperm[i];
}

// Factors one batch element (one-sided) or one half of it (kTwoSided): A'_0 =
// D_0, A'_j = D_j - (c_{j-1} b_{j-1}^T) .* inv(A'_{j-1}) with b = sup, c =
// sub, the LU of each A'_j and its perm written to lu and perm as the CPU
// kernel's. A layer is bt_gj_sweep, the LU store, inv(A'_j) into S and the
// Schur update of the next layer into the registers, barriers between them;
// the next D is prefetched to L2 while the layer is swept. Two-sided, block 2b
// runs this on layers 0..mid-1 (mid = bt_meeting_layer) and leaves D_mid - (c
// b^T) .* inv(A'_{mid-1}) in lu[mid]; block 2b + 1 runs the mirror image on
// layers nz-1..mid+1, A''_j = D_j - (b_j c_j^T) .* inv(A''_{j+1}), and leaves
// its term (b_mid c_mid^T) .* inv(A''_{mid+1}) in `term`. bt_gj_mid_kernel then
// factors the middle layer. The top half's LU is the one-sided kernel's, bit
// for bit.
template <bool kTwoSided>
__global__ void __launch_bounds__(kGjThreads, kGjMinBlocks)
    // size-limit-ok: the fused factor loop; notes "Do not retry" lists kernel restructurings
    bt_gj_factor_kernel(const double* __restrict__ diag, const double* __restrict__ sup, const double* __restrict__ sub,
                        double* __restrict__ lu, int32_t* __restrict__ perm, double* __restrict__ term, int nz,
                        int ni) {
  extern __shared__ double bt_smem[];
  const BtGjSmem m = bt_gj_carve(bt_smem);
  const int blk = ni * ni;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & kLaneMask, warp = tid / kWarpSize;
  const int64_t b = kTwoSided ? blockIdx.x / 2 : blockIdx.x;
  const bool up = kTwoSided && blockIdx.x % 2 != 0;  // the bottom-up half
  const int mid = bt_meeting_layer(nz);
  const int len = !kTwoSided ? nz : (up ? nz - 1 - mid : mid);  // layers this block factors
  if (len == 0) return;
  const int j0 = up ? nz - 1 : 0, step = up ? -1 : 1;
  const double* D = diag + b * nz * static_cast<int64_t>(blk);
  const double* SU = sup + b * static_cast<int64_t>(nz - 1) * ni;
  const double* SB = sub + b * static_cast<int64_t>(nz - 1) * ni;
  // the coupling's row and column factors: sub and sup top-down, the reverse bottom-up
  const double* rowc = up ? SU : SB;
  const double* colc = up ? SB : SU;

  double a[kGjRowSlots][kGjColSlots];
#pragma unroll
  for (int r = 0; r < kGjRowSlots; ++r)
#pragma unroll
    for (int c = 0; c < kGjColSlots; ++c) {
      const int row = lane + kWarpSize * r, col = warp + kGjWarps * c;
      a[r][c] = (row < ni && col < ni) ? D[static_cast<int64_t>(j0) * blk + row * ni + col] : 0.0;
    }

  for (int s = 0; s < len; ++s) {
    const int j = j0 + step * s, jn = j + step;
    if (jn >= 0 && jn < nz)
      for (int off = tid * kGjPrefetchDoubles; off < blk; off += kGjThreads * kGjPrefetchDoubles)
        bt_prefetch_l2(D + static_cast<int64_t>(jn) * blk + off);
    bt_gj_sweep(a, ni, tid, lane, warp, m);
    bt_gj_store(lu + (b * nz + j) * static_cast<int64_t>(blk), perm + (b * nz + j) * static_cast<int64_t>(ni), ni, tid,
                m);
    __syncthreads();
    if (!kTwoSided && s + 1 == len) break;
    {  // inv(A'_j) into S, row-major: inv[pos(row)][sperm(col)] = a[row][col]
      int rpos[kGjRowSlots];
#pragma unroll
      for (int r = 0; r < kGjRowSlots; ++r) {
        const int row = lane + kWarpSize * r;
        rpos[r] = (row < ni) ? m.spos[row] : -1;
      }
#pragma unroll
      for (int c = 0; c < kGjColSlots; ++c) {
        const int col = warp + kGjWarps * c;
        if (col < ni) {
          const int cs = m.sperm[col];
#pragma unroll
          for (int r = 0; r < kGjRowSlots; ++r)
            if (rpos[r] >= 0) m.S[rpos[r] * ni + cs] = a[r][c];
        }
      }
    }
    __syncthreads();
    {  // A'_jn = D_jn - (c b^T) .* inv(A'_j) into the registers; a half's last layer leaves its share of the middle
      const int64_t k = (j < jn) ? j : jn;  // the coupling between layers j and jn
      const double* Dn = D + static_cast<int64_t>(jn) * blk;
      const double* cc = rowc + k * ni;
      const double* bb = colc + k * ni;
      const bool more = !kTwoSided || s + 1 < len;
      double* out = up ? term + b * static_cast<int64_t>(blk) : lu + (b * nz + jn) * static_cast<int64_t>(blk);
      double cr[kGjRowSlots];
#pragma unroll
      for (int r = 0; r < kGjRowSlots; ++r) {
        const int row = lane + kWarpSize * r;
        cr[r] = (row < ni) ? cc[row] : 0.0;
      }
#pragma unroll
      for (int c = 0; c < kGjColSlots; ++c) {
        const int col = warp + kGjWarps * c;
        const double bs = (col < ni) ? bb[col] : 0.0;
#pragma unroll
        for (int r = 0; r < kGjRowSlots; ++r) {
          const int row = lane + kWarpSize * r, e = row * ni + col;
          if (more) {
            a[r][c] = (row < ni && col < ni) ? Dn[e] - (cr[r] * bs) * m.S[e] : 0.0;
          } else if (row < ni && col < ni) {
            out[e] = up ? (cr[r] * bs) * m.S[e] : Dn[e] - (cr[r] * bs) * m.S[e];
          }
        }
      }
    }
    __syncthreads();
  }
}

// The middle layer of the two-sided factor, one block per batch element: A*_mid
// = (D_mid - T_top) - T_bot, the first difference left in lu[mid] by the top
// half (D_mid when no layer is above it), T_bot in `term` (none when no layer
// is below it); its LU and perm into lu[mid] and perm[mid].
__global__ void __launch_bounds__(kGjThreads, kGjMinBlocks)
    bt_gj_mid_kernel(const double* __restrict__ diag, double* __restrict__ lu, int32_t* __restrict__ perm,
                     const double* __restrict__ term, int nz, int ni) {
  extern __shared__ double bt_smem[];
  const BtGjSmem m = bt_gj_carve(bt_smem);
  const int blk = ni * ni;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & kLaneMask, warp = tid / kWarpSize;
  const int64_t b = blockIdx.x;
  const int mid = bt_meeting_layer(nz);
  const bool above = mid > 0, below = nz - 1 - mid > 0;
  const double* Dm = diag + (b * nz + mid) * static_cast<int64_t>(blk);
  double* Lm = lu + (b * nz + mid) * static_cast<int64_t>(blk);
  const double* Tb = term + b * static_cast<int64_t>(blk);
  double a[kGjRowSlots][kGjColSlots];
#pragma unroll
  for (int r = 0; r < kGjRowSlots; ++r)
#pragma unroll
    for (int c = 0; c < kGjColSlots; ++c) {
      const int row = lane + kWarpSize * r, col = warp + kGjWarps * c, e = row * ni + col;
      a[r][c] = (row < ni && col < ni) ? (above ? Lm[e] : Dm[e]) - (below ? Tb[e] : 0.0) : 0.0;
    }
  bt_gj_sweep(a, ni, tid, lane, warp, m);  // its barriers order every read of Lm before the store
  bt_gj_store(Lm, perm + (b * nz + mid) * static_cast<int64_t>(ni), ni, tid, m);
}

// Copies one layer's LU block into shared memory with threads t0, t0 + n0, ...
// The caller barriers. While warp 0 substitutes, the other warps call this as
// the prefetch, so the global latency hides behind the solve. Each thread
// issues all its 8-byte copies with cp.async and waits once, so its whole
// share is in flight together; a load-then-store loop keeps one load per
// thread in flight, and on a GH200 that latency bound the solve (78% of its
// stall samples, at the shared-memory store).
__device__ inline void bt_load_block(double* A, const double* L, int blk, int t0, int n0) {
  for (int i = t0; i < blk; i += n0) {
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(A + i));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(dst), "l"(__cvta_generic_to_global(L + i))
                 : "memory");
  }
  asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
}

__device__ inline void bt_swap(double*& a, double*& b) {
  double* t = a;
  a = b;
  b = t;
}

// One solve block's shared buffers, thread roles and batch element operands.
// Warp 0 runs every substitution. With two buffers the other warps prefetch the
// next layer's LU into An meanwhile (a one-warp block does both in turn); with
// one (kOneBuf, An = Ac) all threads load it after the substitution. Shared:
// the current and the prefetched LU (ni^2 doubles each; one with kOneBuf), t
// and u (ni each), and for the two-sided kernels the middle layer's solution
// (ni).
struct BtSolveBlock {
  double* Ac;  // the layer being solved
  double* An;  // the layer being prefetched
  double* t;   // one layer's solution
  double* u;   // the permuted rhs the substitution consumes
  const double* L;
  const int32_t* P;
  const double* S;  // sup
  const double* C;  // sub
  const double* R;
  double* X;
  int ni, blk, tid, nt, warp, lane, prefetch_tid, prefetch_nt;
  bool prefetches;
};

// Forward sweep over the n layers j0, j0 + step, ...: r'_j = r_j - k .* (A'^{-1}
// r') of the layer before, k the coupling between them (sub top-down, sup
// bottom-up), into X; the last layer's r' goes to `last`, or with `term` only
// k .* (A'^{-1} r'), a bottom-up half's share of the middle row. With `keep`
// the last layer's LU is left in Ac and its permuted r' in u. Per layer the
// barriers are: u filled and An free (one buffer: the layer loaded); the
// substitution done and the prefetch staged; r'_j complete before its permuted
// read.
template <bool kOneBuf, int NB>
__device__ void bt_forward(BtSolveBlock& c, int j0, int step, int n, const double* coupling, double* last, bool term,
                           bool keep) {
  const int ni = c.ni;
  for (int i = c.tid; i < ni; i += c.nt)
    c.X[static_cast<int64_t>(j0) * ni + i] = c.R[static_cast<int64_t>(j0) * ni + i];
  bt_load_block(c.Ac, c.L + static_cast<int64_t>(j0) * c.blk, c.blk, c.tid, c.nt);
  __syncthreads();
  for (int i = c.tid; i < ni; i += c.nt)
    c.u[i] = c.X[static_cast<int64_t>(j0) * ni + c.P[static_cast<int64_t>(j0) * ni + i]];
  for (int q = 1; q < n; ++q) {
    const int j = j0 + step * q;
    const bool fin = q == n - 1, load = !fin || keep;
    __syncthreads();  // u filled, An free
    if (!kOneBuf && c.prefetches && load)
      bt_load_block(c.An, c.L + static_cast<int64_t>(j) * c.blk, c.blk, c.prefetch_tid, c.prefetch_nt);
    if (c.warp == 0) bt_lu_solve_warp0<NB>(c.Ac, ni, c.u, c.t, c.lane);
    __syncthreads();  // t = A'^{-1} r' of the layer before, An staged
    if (kOneBuf && load) bt_load_block(c.Ac, c.L + static_cast<int64_t>(j) * c.blk, c.blk, c.tid, c.nt);
    const double* k = coupling + static_cast<int64_t>(step > 0 ? j - 1 : j) * ni;
    double* out = fin ? last : c.X + static_cast<int64_t>(j) * ni;
    if (fin && term) {
      for (int i = c.tid; i < ni; i += c.nt) out[i] = k[i] * c.t[i];
    } else {
      for (int i = c.tid; i < ni; i += c.nt) out[i] = c.R[static_cast<int64_t>(j) * ni + i] - k[i] * c.t[i];
    }
    __syncthreads();  // r'_j complete
    if (load) {
      const int32_t* Pj = c.P + static_cast<int64_t>(j) * ni;
      for (int i = c.tid; i < ni; i += c.nt) c.u[i] = out[Pj[i]];
      if (!kOneBuf) bt_swap(c.Ac, c.An);
    }
  }
}

// out = A^{-1} u on the layer in Ac; with two buffers the layer `next` (none if
// negative) is prefetched meanwhile.
template <bool kOneBuf, int NB>
__device__ void bt_solve_layer(BtSolveBlock& c, double* out, int next) {
  __syncthreads();  // u filled, An free
  if (!kOneBuf && c.prefetches && next >= 0)
    bt_load_block(c.An, c.L + static_cast<int64_t>(next) * c.blk, c.blk, c.prefetch_tid, c.prefetch_nt);
  if (c.warp == 0) bt_lu_solve_warp0<NB>(c.Ac, c.ni, c.u, out, c.lane);
  __syncthreads();
  if (!kOneBuf) bt_swap(c.Ac, c.An);
}

// Back substitution over the n layers j0, j0 + step, ..., each from the
// solution of the layer before it (x_first for the first): x_j = A'_j^{-1}
// (r'_j - k .* x_before), k their coupling (sup top-down, sub bottom-up),
// gathered straight into permuted order. On entry Ac holds layer j0's LU (two
// buffers).
template <bool kOneBuf, int NB>
__device__ void bt_backward(BtSolveBlock& c, int j0, int step, int n, const double* coupling, const double* x_first) {
  const int ni = c.ni;
  for (int q = 0; q < n; ++q) {
    const int j = j0 + step * q;
    if (kOneBuf) bt_load_block(c.Ac, c.L + static_cast<int64_t>(j) * c.blk, c.blk, c.tid, c.nt);
    const double* xb = (q == 0) ? x_first : c.X + static_cast<int64_t>(j - step) * ni;
    const double* k = coupling + static_cast<int64_t>(step > 0 ? j - 1 : j) * ni;
    const double* rj = c.X + static_cast<int64_t>(j) * ni;
    const int32_t* Pj = c.P + static_cast<int64_t>(j) * ni;
    for (int i = c.tid; i < ni; i += c.nt) {
      const int p = Pj[i];
      c.u[i] = rj[p] - k[p] * xb[p];
    }
    __syncthreads();  // u filled, An free
    if (!kOneBuf && c.prefetches && q + 1 < n)
      bt_load_block(c.An, c.L + static_cast<int64_t>(j + step) * c.blk, c.blk, c.prefetch_tid, c.prefetch_nt);
    if (c.warp == 0) bt_lu_solve_warp0<NB>(c.Ac, ni, c.u, c.X + static_cast<int64_t>(j) * ni, c.lane);
    __syncthreads();  // x_j written, An staged
    if (!kOneBuf) bt_swap(c.Ac, c.An);
  }
}

// What a solve kernel computes: the whole system (one block per rhs batch
// element), or the two-sided pair's forward and backward launches (two blocks
// per element, the top-down and the bottom-up half).
enum BtSolvePass { kBtOneSided, kBtTwoSidedForward, kBtTwoSidedBackward, kBtNumPasses };

// Solves one rhs batch element on the factors bt_index maps it to: the forward
// sweep r'_0 = r_0, r'_j = r_j - c_{j-1} .* (A'_{j-1}^{-1} r'_{j-1}), then
// k_last = A'^{-1} r'_last and k_j = A'_j^{-1} (r'_j - b_j .* k_{j+1}); x holds
// r' until k overwrites it. Two-sided, on the two-sided factors: the forward
// launch sweeps each half toward the middle, the top half leaving r'_mid less
// its term in work[0], the bottom half its term in work[1]; the backward launch
// solves the middle layer in both blocks (the same operations) and
// back-substitutes each half outward; the top block writes x_mid.
template <int kPass, bool kOneBuf, int NB>
__global__ void __launch_bounds__(2 * kWarpSize * NB, kSolveMinBlocks[NB])
    bt_solve_kernel(const double* __restrict__ lu, const int32_t* __restrict__ perm, const double* __restrict__ sup,
                    const double* __restrict__ sub, const double* __restrict__ rhs, double* __restrict__ x,
                    double* __restrict__ work, int nz, int ni, BtBcast s) {
  extern __shared__ double bt_smem[];
  constexpr bool kTwoSided = kPass != kBtOneSided;
  const int64_t b = kTwoSided ? blockIdx.x / 2 : blockIdx.x;
  const bool up = kTwoSided && blockIdx.x % 2 != 0;  // the bottom-up half
  BtSolveBlock c;
  c.ni = ni;
  c.blk = ni * ni;  // fits an int: the block lives in shared memory
  c.Ac = bt_smem;
  c.An = kOneBuf ? c.Ac : c.Ac + c.blk;
  c.t = c.An + c.blk;
  c.u = c.t + ni;
  c.tid = static_cast<int>(threadIdx.x);
  c.nt = static_cast<int>(blockDim.x);
  c.warp = c.tid / kWarpSize;
  c.lane = c.tid & kLaneMask;
  const int64_t band = static_cast<int64_t>(nz - 1) * ni;
  c.L = lu + bt_index(b, s, kBtLu) * nz * c.blk;
  c.P = perm + bt_index(b, s, kBtPerm) * nz * ni;
  c.S = sup + bt_index(b, s, kBtSup) * band;
  c.C = sub + bt_index(b, s, kBtSub) * band;
  c.R = rhs + b * nz * ni;
  c.X = x + b * nz * ni;
  c.prefetches = (c.nt == kWarpSize) || (c.warp != 0);
  c.prefetch_tid = (c.nt > kWarpSize) ? c.tid - kWarpSize : c.tid;
  c.prefetch_nt = (c.nt > kWarpSize) ? c.nt - kWarpSize : c.nt;

  if constexpr (kPass == kBtOneSided) {
    double* x_last = c.X + static_cast<int64_t>(nz - 1) * ni;
    bt_forward<kOneBuf, NB>(c, 0, 1, nz, c.C, x_last, false, true);
    bt_solve_layer<kOneBuf, NB>(c, x_last, nz - 2);
    bt_backward<kOneBuf, NB>(c, nz - 2, -1, nz - 1, c.S, x_last);
  } else {
    const int mid = bt_meeting_layer(nz), len = up ? nz - 1 - mid : mid;  // the half's layers
    double* W = work + b * 2 * ni;  // [r'_mid less the bottom term, the bottom term]
    if (len == 0 && (kPass == kBtTwoSidedForward || up)) return;
    if constexpr (kPass == kBtTwoSidedForward) {
      if (up) {
        bt_forward<kOneBuf, NB>(c, nz - 1, -1, len + 1, c.S, W + ni, true, false);
      } else {
        bt_forward<kOneBuf, NB>(c, 0, 1, len + 1, c.C, W, false, false);
      }
    } else {
      double* xm = c.u + ni;
      const bool below = nz - 1 - mid > 0;
      bt_load_block(c.Ac, c.L + static_cast<int64_t>(mid) * c.blk, c.blk, c.tid, c.nt);
      const int32_t* Pm = c.P + static_cast<int64_t>(mid) * ni;
      for (int i = c.tid; i < ni; i += c.nt) {
        const int p = Pm[i];
        c.u[i] = (mid > 0 ? W[p] : c.R[static_cast<int64_t>(mid) * ni + p]) - (below ? W[ni + p] : 0.0);
      }
      const int first = up ? mid + 1 : mid - 1;  // the half's first layer outward
      bt_solve_layer<kOneBuf, NB>(c, xm, len > 0 ? first : -1);
      if (!up)
        for (int i = c.tid; i < ni; i += c.nt) c.X[static_cast<int64_t>(mid) * ni + i] = xm[i];
      bt_backward<kOneBuf, NB>(c, first, up ? 1 : -1, len, up ? c.C : c.S, xm);
    }
  }
}

// Threads per block of the solve: 2 ni rounded up to a warp (192 at ni = 89),
// at most 2 NB warps; warp 0 substitutes while the others prefetch.
int bt_threads(int ni) { return (2 * ni + kWarpSize - 1) / kWarpSize * kWarpSize; }

// Dynamic shared memory of each kernel; the layouts are in the kernels.
size_t bt_gj_factor_shmem(int ni) { return (kGjOffS + static_cast<size_t>(ni) * ni) * sizeof(double); }

size_t bt_solve_shmem(int ni, bool one_buf, bool two_sided) {
  return ((one_buf ? 1 : 2) * static_cast<size_t>(ni) * ni + (two_sided ? 3 : 2) * static_cast<size_t>(ni)) *
         sizeof(double);
}

using BtSolveKernel = void (*)(const double*, const int32_t*, const double*, const double*, const double*, double*,
                               double*, int, int, BtBcast);

// The solve kernel of a pass with one or two buffers and NB register rows per lane.
BtSolveKernel bt_solve_kernel_for(int pass, bool one_buf, int nb) {
  static const BtSolveKernel k[kBtNumPasses][2][kMaxNb] = {
      {{bt_solve_kernel<kBtOneSided, false, 1>, bt_solve_kernel<kBtOneSided, false, 2>,
        bt_solve_kernel<kBtOneSided, false, 3>},
       {bt_solve_kernel<kBtOneSided, true, 1>, bt_solve_kernel<kBtOneSided, true, 2>,
        bt_solve_kernel<kBtOneSided, true, 3>}},
      {{bt_solve_kernel<kBtTwoSidedForward, false, 1>, bt_solve_kernel<kBtTwoSidedForward, false, 2>,
        bt_solve_kernel<kBtTwoSidedForward, false, 3>},
       {bt_solve_kernel<kBtTwoSidedForward, true, 1>, bt_solve_kernel<kBtTwoSidedForward, true, 2>,
        bt_solve_kernel<kBtTwoSidedForward, true, 3>}},
      {{bt_solve_kernel<kBtTwoSidedBackward, false, 1>, bt_solve_kernel<kBtTwoSidedBackward, false, 2>,
        bt_solve_kernel<kBtTwoSidedBackward, false, 3>},
       {bt_solve_kernel<kBtTwoSidedBackward, true, 1>, bt_solve_kernel<kBtTwoSidedBackward, true, 2>,
        bt_solve_kernel<kBtTwoSidedBackward, true, 3>}}};
  return k[pass][one_buf][nb - 1];
}

// Per device: the most dynamic shared memory every kernel may use and the SM
// count, or the CUDA error that stopped the opt-in.
struct BtOptIn {
  cudaError_t status;
  int limit;
  int sms;
};

// Dynamic shared memory above the 48 KB default needs a per-kernel opt-in.
// The factor and every solve kernel are opted in once per device, to the device's maximum, so a
// call changes no attribute: two differently sized calls cannot race on one,
// and only the launch happens while XLA records a command buffer. XLA makes
// the device's context current before calling a handler, so
// cudaFuncSetAttribute acts on `device`.
BtOptIn bt_opt_in(int device) {
  static std::mutex mu;
  static std::unordered_map<int, BtOptIn> done;
  std::lock_guard<std::mutex> lock(mu);
  const auto it = done.find(device);
  if (it != done.end()) return it->second;
  int optin = 0, sms = 0;
  cudaError_t r = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  if (r == cudaSuccess) r = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  int limit = optin;
  constexpr int kFactorKernels = 3;
  const void* kernels[kFactorKernels + kBtNumPasses * 2 * kMaxNb] = {
      reinterpret_cast<const void*>(bt_gj_factor_kernel<false>),
      reinterpret_cast<const void*>(bt_gj_factor_kernel<true>), reinterpret_cast<const void*>(bt_gj_mid_kernel)};
  int n = kFactorKernels;
  for (int pass = 0; pass < kBtNumPasses; ++pass)
    for (int b = 0; b < 2; ++b)
      for (int nb = 1; nb <= kMaxNb; ++nb)
        kernels[n++] = reinterpret_cast<const void*>(bt_solve_kernel_for(pass, b, nb));
  for (const void* k : kernels) {
    cudaFuncAttributes a = {};
    if (r == cudaSuccess) r = cudaFuncGetAttributes(&a, k);
    // the opt-in maximum bounds static plus dynamic shared memory
    const int dyn = optin - static_cast<int>(a.sharedSizeBytes);
    if (r == cudaSuccess && dyn < limit) limit = dyn;
    if (r == cudaSuccess) r = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
  }
  done[device] = BtOptIn{r, limit, sms};
  return done[device];
}

// The device's opt-in (bt_opt_in) in *opt, or the error that stopped it.
ffi::Error bt_opt_in_checked(int device, BtOptIn* opt) {
  *opt = bt_opt_in(device);
  if (opt->status != cudaSuccess) {
    return ffi::Error::Internal(std::string("block-Thomas shared-memory opt-in failed: ") +
                                cudaGetErrorString(opt->status));
  }
  return ffi::Error::Success();
}

// An error unless `bytes` of dynamic shared memory fit the opted-in limit.
ffi::Error bt_shared_fits(size_t bytes, const BtOptIn& opt) {
  if (bytes > static_cast<size_t>(opt.limit)) {
    return ffi::Error::InvalidArgument("block-Thomas needs " + std::to_string(bytes) +
                                       " B of shared memory per block; this device allows " +
                                       std::to_string(opt.limit));
  }
  return ffi::Error::Success();
}

// VULCAN3_BT_BUFFERS, read once per process: unset or empty picks the
// variant per call (bt_choose); "1" or "2" forces the one- or two-buffer
// kernels, for the A/B and the byte-identity test.
const char* bt_forced_buffers() {
  static const char* const v = [] {
    const char* e = std::getenv("VULCAN3_BT_BUFFERS");
    return (e == nullptr) ? "" : e;
  }();
  return v;
}

// Sets *one_buf to the variant a call of `batch` blocks launches. Two buffers
// when they fit the device and need no more waves than one, a wave being the
// SM count times the blocks of that variant resident on an SM (the occupancy
// calculator, so the device's shared memory per SM, registers and block limit
// all count): at equal waves the two-buffer kernel is as fast or faster (it
// prefetches). Returns the error that forbids the launch, if any.
ffi::Error bt_choose(int device, int64_t batch, const void* two, size_t shmem2, const void* one, size_t shmem1,
                     int threads, bool* one_buf) {
  BtOptIn opt;
  ffi::Error err = bt_opt_in_checked(device, &opt);
  if (err.failure()) return err;
  const char* forced = bt_forced_buffers();
  if (std::strcmp(forced, "1") == 0 || std::strcmp(forced, "2") == 0) {
    *one_buf = forced[0] == '1';
  } else if (forced[0] != '\0') {
    return ffi::Error::InvalidArgument(std::string("VULCAN3_BT_BUFFERS=") + forced + ": expected 1, 2 or unset");
  } else if (shmem2 > static_cast<size_t>(opt.limit)) {
    *one_buf = true;
  } else {
    int per_sm2 = 0, per_sm1 = 0;
    cudaError_t r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm2, two, threads, shmem2);
    if (r == cudaSuccess) r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm1, one, threads, shmem1);
    if (r != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(r));
    const auto waves = [&](int per_sm) {  // no resident block: never chosen
      const int64_t w = static_cast<int64_t>(per_sm) * opt.sms;
      return (w > 0) ? (batch + w - 1) / w : std::numeric_limits<int64_t>::max();
    };
    *one_buf = waves(per_sm1) < waves(per_sm2);
  }
  return bt_shared_fits(*one_buf ? shmem1 : shmem2, opt);
}

// The launch's own error, if any; execution errors surface on the stream.
ffi::Error bt_launch_status() {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(e));
  return ffi::Error::Success();
}

// Checks a factor call and launches it: one-sided when term is null, else the
// two-sided halves (two blocks per batch element) and the middle layer.
ffi::Error bt_factor(cudaStream_t stream, int32_t device, ffi::Buffer<ffi::F64> diag, ffi::Buffer<ffi::F64> sup,
                     ffi::Buffer<ffi::F64> sub, ffi::ResultBuffer<ffi::F64> lu, ffi::ResultBuffer<ffi::S32> perm,
                     double* term) {
  BtShape shape;
  ffi::Error err = bt_check_factor(diag, sup, sub, *lu, *perm, &shape);
  if (err.failure()) return err;
  if (shape.batch == 0 || shape.ni == 0) return ffi::Error::Success();
  if ((term == nullptr ? 1 : 2) * shape.batch > kMaxGridX) {
    return ffi::Error::InvalidArgument("batch exceeds the CUDA grid limit");
  }
  if (shape.ni > kGjMaxNi) return ffi::Error::InvalidArgument("the CUDA factor takes ni <= 96");
  BtOptIn opt;
  err = bt_opt_in_checked(device, &opt);
  if (err.failure()) return err;
  const size_t shmem = bt_gj_factor_shmem(shape.ni);
  err = bt_shared_fits(shmem, opt);
  if (err.failure()) return err;
  const auto blocks = static_cast<unsigned int>(shape.batch);
  if (term == nullptr) {
    bt_gj_factor_kernel<false><<<blocks, kGjThreads, shmem, stream>>>(diag.typed_data(), sup.typed_data(),
                                                                      sub.typed_data(), lu->typed_data(),
                                                                      perm->typed_data(), nullptr, shape.nz, shape.ni);
  } else {
    bt_gj_factor_kernel<true><<<2 * blocks, kGjThreads, shmem, stream>>>(diag.typed_data(), sup.typed_data(),
                                                                         sub.typed_data(), lu->typed_data(),
                                                                         perm->typed_data(), term, shape.nz, shape.ni);
    bt_gj_mid_kernel<<<blocks, kGjThreads, shmem, stream>>>(diag.typed_data(), lu->typed_data(), perm->typed_data(),
                                                            term, shape.nz, shape.ni);
  }
  return bt_launch_status();
}

// Checks a solve call and launches it: one-sided when work is null, else the
// two-sided forward and backward passes (two blocks per rhs batch element).
ffi::Error bt_solve(cudaStream_t stream, int32_t device, ffi::Buffer<ffi::F64> lu, ffi::Buffer<ffi::S32> perm,
                    ffi::Buffer<ffi::F64> sup, ffi::Buffer<ffi::F64> sub, ffi::Buffer<ffi::F64> rhs,
                    ffi::ResultBuffer<ffi::F64> x, double* work) {
  BtShape shape;
  BtBcast s;
  ffi::Error err = bt_check_solve(lu, perm, sup, sub, rhs, *x, &shape, &s);
  if (err.failure()) return err;
  if (shape.batch == 0 || shape.ni == 0) return ffi::Error::Success();
  const bool two_sided = work != nullptr;
  const int64_t blocks = (two_sided ? 2 : 1) * shape.batch;
  if (blocks > kMaxGridX) return ffi::Error::InvalidArgument("batch exceeds the CUDA grid limit");
  const int nb = (shape.ni + kWarpSize - 1) / kWarpSize;
  if (nb > kMaxNb) {
    return ffi::Error::InvalidArgument("block-Thomas solve holds at most " + std::to_string(kMaxNb * kWarpSize) +
                                       " rows per block in registers; ni = " + std::to_string(shape.ni));
  }
  // the two-sided passes share one layout; the backward one is chosen on
  const int pass = two_sided ? kBtTwoSidedBackward : kBtOneSided;
  const int threads = bt_threads(shape.ni);
  bool one_buf = false;
  err = bt_choose(device, blocks, reinterpret_cast<const void*>(bt_solve_kernel_for(pass, false, nb)),
                  bt_solve_shmem(shape.ni, false, two_sided),
                  reinterpret_cast<const void*>(bt_solve_kernel_for(pass, true, nb)),
                  bt_solve_shmem(shape.ni, true, two_sided), threads, &one_buf);
  if (err.failure()) return err;
  const size_t shmem = bt_solve_shmem(shape.ni, one_buf, two_sided);
  const auto launch = [&](int p) {
    bt_solve_kernel_for(p, one_buf, nb)<<<static_cast<unsigned int>(blocks), threads, shmem, stream>>>(
        lu.typed_data(), perm.typed_data(), sup.typed_data(), sub.typed_data(), rhs.typed_data(), x->typed_data(), work,
        shape.nz, shape.ni, s);
  };
  if (two_sided) {
    launch(kBtTwoSidedForward);
    launch(kBtTwoSidedBackward);
  } else {
    launch(kBtOneSided);
  }
  return bt_launch_status();
}

ffi::Error FactorImplCuda(cudaStream_t stream, int32_t device, ffi::Buffer<ffi::F64> diag, ffi::Buffer<ffi::F64> sup,
                          ffi::Buffer<ffi::F64> sub, ffi::ResultBuffer<ffi::F64> lu, ffi::ResultBuffer<ffi::S32> perm) {
  return bt_factor(stream, device, diag, sup, sub, lu, perm, nullptr);
}

ffi::Error SolveImplCuda(cudaStream_t stream, int32_t device, ffi::Buffer<ffi::F64> lu, ffi::Buffer<ffi::S32> perm,
                         ffi::Buffer<ffi::F64> sup, ffi::Buffer<ffi::F64> sub, ffi::Buffer<ffi::F64> rhs,
                         ffi::ResultBuffer<ffi::F64> x) {
  return bt_solve(stream, device, lu, perm, sup, sub, rhs, x, nullptr);
}

// The two-sided pair (VULCAN3_BT_SIDES=2): term [..., ni, ni] and work [..., 2,
// ni] are scratch outputs between the launches, their leading dimensions the
// factor's and the rhs's.
ffi::Error Factor2ImplCuda(cudaStream_t stream, int32_t device, ffi::Buffer<ffi::F64> diag, ffi::Buffer<ffi::F64> sup,
                           ffi::Buffer<ffi::F64> sub, ffi::ResultBuffer<ffi::F64> lu, ffi::ResultBuffer<ffi::S32> perm,
                           ffi::ResultBuffer<ffi::F64> term) {
  const Dims dims = diag.dimensions();
  if (dims.size() < 3 ||
      !bt_shape_is(term->dimensions(), dims.first(dims.size() - 3), {dims[dims.size() - 1], dims[dims.size() - 1]})) {
    return ffi::Error::InvalidArgument("term must be [..., ni, ni], diag's leading dimensions");
  }
  return bt_factor(stream, device, diag, sup, sub, lu, perm, term->typed_data());
}

ffi::Error Solve2ImplCuda(cudaStream_t stream, int32_t device, ffi::Buffer<ffi::F64> lu, ffi::Buffer<ffi::S32> perm,
                          ffi::Buffer<ffi::F64> sup, ffi::Buffer<ffi::F64> sub, ffi::Buffer<ffi::F64> rhs,
                          ffi::ResultBuffer<ffi::F64> x, ffi::ResultBuffer<ffi::F64> work) {
  const Dims rd = rhs.dimensions();
  if (rd.size() < 2 || !bt_shape_is(work->dimensions(), rd.first(rd.size() - 2), {2, rd[rd.size() - 1]})) {
    return ffi::Error::InvalidArgument("work must be [..., 2, ni], the rhs's leading dimensions");
  }
  return bt_solve(stream, device, lu, perm, sup, sub, rhs, x, work->typed_data());
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(VulcanBtFactorCuda, FactorImplCuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(VulcanBtSolveCuda, SolveImplCuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(VulcanBtFactor2Cuda, Factor2ImplCuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(VulcanBtSolve2Cuda, Solve2ImplCuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>(),
                              {ffi::Traits::kCmdBufferCompatible});
