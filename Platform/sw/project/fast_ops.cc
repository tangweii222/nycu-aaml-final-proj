#if TFLM_MODEL_ENABLED  // needs the TFLM sources, prepared only when a model is embedded
// See fast_ops.h. All arithmetic below is copied from, or calls, the TFLM
// reference implementation so that results are bit-identical.
// Drop gemmlowp's assert() range checks in this translation unit only (they
// sit inside the per-element fixed-point helpers). Results are unchanged.
#ifndef NDEBUG
#define NDEBUG 1
#endif
#include "fast_ops.h"
#include "fast_recip.h"

#include "cls_skip.h"
#include "npu_cache.h"
#include "npu_cp.h"
#include "npu_ew.h"
#include "npu_gemm.h"
#include "npu_sm.h"
#if NPU_OP_PROFILE
#include "perf.h"
uint64_t g_softmax_prof[3];  // table build, max+sum, output
// NPU softmax rows: [0] stats, [1] reciprocal, [2] out, [3] rows; MEAN: [4] row sums, [5] finish
uint64_t g_sm_mean_prof[6];
#define SM_T() perf_get_mcycle64()
#else
#define SM_T() 0ull
#endif

#include <algorithm>
#include <limits>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
#if FAST_OPS_SELFTEST
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cmath>

#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/internal/reference/transpose.h"
#endif

namespace fast_ops {
namespace {

using tflite::ArithmeticParams;
using tflite::MultiplyByQuantizedMultiplier;
using tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp;
using tflite::RuntimeShape;

// Below this many output elements, building 256-entry tables costs more than
// it saves; compute every element directly instead.
constexpr int kTableMinElems = 2048;

inline int32_t Clamp(int32_t v, int32_t lo, int32_t hi) {
  return std::min(hi, std::max(lo, v));
}

// gemmlowp::SaturatingRoundingDoublingHighMul(a, b) for b >= 0.
// Reference: nudge = ab >= 0 ? 2^30 : 1 - 2^30, then (ab + nudge) / 2^31
// truncated toward zero. For ab < 0 that truncation equals
// floor((ab + 1 - 2^30 + 2^31 - 1) / 2^31) = floor((ab + 2^30) / 2^31), which
// is the same expression as the ab >= 0 case, so both reduce to one
// arithmetic shift. The saturating case (a == b == INT32_MIN) cannot occur
// because b >= 0.
inline int32_t Srdhm(int32_t a, int32_t b) {
  const int64_t ab = static_cast<int64_t>(a) * b;
  return static_cast<int32_t>((ab + (static_cast<int64_t>(1) << 30)) >> 31);
}

// Precomputed gemmlowp::RoundingDivideByPOT(x, exponent) + the left shift of
// MultiplyByQuantizedMultiplier, so the per-element path has no branches.
struct Requant {
  int32_t mult;
  int left;
  int right;
  int32_t mask;
  int32_t half;
  // MultiplyByQuantizedMultiplier(int32 x, mult, shift) (double rounding).
  static bool FromShift(int32_t mult, int shift, Requant* r) {
    if (mult < 0 || shift > 30 || shift < -31) return false;
    r->mult = mult;
    r->left = shift > 0 ? shift : 0;
    r->right = shift > 0 ? 0 : -shift;
    r->mask = static_cast<int32_t>((static_cast<int64_t>(1) << r->right) - 1);
    r->half = r->mask >> 1;
    return true;
  }
  // MultiplyByQuantizedMultiplierSmallerThanOneExp: only valid for shift <= 0.
  static bool FromSmallerThanOne(int32_t mult, int shift, Requant* r) {
    if (shift > 0) return false;
    return FromShift(mult, shift, r);
  }
  inline int32_t Apply(int32_t x) const {
    const int32_t h = Srdhm(x * (1 << left), mult);
    const int32_t rem = h & mask;
    const int32_t thr = half + (h < 0 ? 1 : 0);
    return (h >> right) + (rem > thr ? 1 : 0);
  }
};

// ---------------------------------------------------------------------------
// Broadcast walker: same iteration order and operand selection as
// BroadcastBinaryFunction4DSlow, with strides instead of SubscriptToIndex.
struct Walk {
  int ext[4];   // output extents (extended to 4D)
  int st1[4];   // input1 strides (0 on broadcast dims)
  int st2[4];   // input2 strides
  int sto[4];   // output strides (dense)
  int rows2;    // how many indices of axis 2 (= output axis -2) to compute
};

bool MakeWalk(const RuntimeShape& s1, const RuntimeShape& s2,
              const RuntimeShape& so, Walk* w) {
  if (s1.DimensionsCount() > 4 || s2.DimensionsCount() > 4 ||
      so.DimensionsCount() > 4) {
    return false;
  }
  tflite::NdArrayDesc<4> d1, d2;
  tflite::NdArrayDescsForElementwiseBroadcast(s1, s2, &d1, &d2);
  const RuntimeShape eo = RuntimeShape::ExtendedShape(4, so);
  for (int i = 0; i < 4; ++i) {
    w->ext[i] = eo.Dims(i);
    // The descriptors must describe exactly the output extents.
    if (d1.extents[i] != w->ext[i] || d2.extents[i] != w->ext[i]) return false;
    // On an extent-1 axis the index is always 0, so its stride is irrelevant;
    // zero it so broadcast patterns are recognised by their strides alone.
    w->st1[i] = w->ext[i] == 1 ? 0 : d1.strides[i];
    w->st2[i] = w->ext[i] == 1 ? 0 : d2.strides[i];
  }
  w->sto[3] = 1;
  w->sto[2] = w->ext[3];
  w->sto[1] = w->ext[2] * w->sto[2];
  w->sto[0] = w->ext[1] * w->sto[1];
  // Last-layer [CLS] skipping: only index 0 of the output's second-to-last
  // axis is consumed (cls_skip.h); the other rows are left untouched.
  w->rows2 = cls_skip::Row0Only() ? 1 : w->ext[2];
  return true;
}

// ---------------------------------------------------------------------------
// Table-lookup maps with 32-bit loads/stores (four int8 per memory
// instruction) wherever the pointers share their alignment. Measured on the
// board this helps the pure lookup loops (row / column / scalar tables) by
// ~20%, but slows the heavier dense and Softmax loops, which therefore keep
// byte accesses. f sees exactly the same elements, so results are unchanged.
typedef uint32_t __attribute__((may_alias)) u32a;

inline uint32_t Pack4(int8_t r0, int8_t r1, int8_t r2, int8_t r3) {
  return static_cast<uint32_t>(static_cast<uint8_t>(r0)) |
         (static_cast<uint32_t>(static_cast<uint8_t>(r1)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(r2)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(r3)) << 24);
}
inline int8_t Byte(uint32_t w, int k) { return static_cast<int8_t>(w >> (8 * k)); }

// o[i] = f(i, a[i]) for i in [0, n).
template <typename F>
inline void Map1(const int8_t* a, int8_t* o, int n, const F& f) {
  int i = 0;
  if (((reinterpret_cast<uintptr_t>(a) ^ reinterpret_cast<uintptr_t>(o)) & 3) == 0) {
    for (; i < n && (reinterpret_cast<uintptr_t>(o + i) & 3); ++i) o[i] = f(i, a[i]);
    for (; i + 4 <= n; i += 4) {
      const uint32_t w = *reinterpret_cast<const u32a*>(a + i);
      *reinterpret_cast<u32a*>(o + i) =
          Pack4(f(i, Byte(w, 0)), f(i + 1, Byte(w, 1)), f(i + 2, Byte(w, 2)),
                f(i + 3, Byte(w, 3)));
    }
  }
  for (; i < n; ++i) o[i] = f(i, a[i]);
}

template <typename F>
inline void InnerLoop(int n, const int8_t* a, int sa, const int8_t* b, int sb,
                      int8_t* o, const F& f) {
  if (sa == 1 && sb == 1) {
    for (int i = 0; i < n; ++i) o[i] = f(a[i], b[i]);
  } else if (sa == 1 && sb == 0) {
    const int8_t bv = *b;
    Map1(a, o, n, [&f, bv](int, int8_t x) -> int8_t { return f(x, bv); });
  } else if (sa == 0 && sb == 1) {
    const int8_t av = *a;
    Map1(b, o, n, [&f, av](int, int8_t x) -> int8_t { return f(av, x); });
  } else {
    for (int i = 0; i < n; ++i) o[i] = f(a[i * sa], b[i * sb]);
  }
}

template <typename F>
void RunWalk(const Walk& w, const int8_t* d1, const int8_t* d2, int8_t* out,
             const F& f) {
  for (int i0 = 0; i0 < w.ext[0]; ++i0) {
    for (int i1 = 0; i1 < w.ext[1]; ++i1) {
      for (int i2 = 0; i2 < w.rows2; ++i2) {
        const int8_t* a = d1 + i0 * w.st1[0] + i1 * w.st1[1] + i2 * w.st1[2];
        const int8_t* b = d2 + i0 * w.st2[0] + i1 * w.st2[1] + i2 * w.st2[2];
        int8_t* o = out + i0 * w.sto[0] + i1 * w.sto[1] + i2 * w.sto[2];
        InnerLoop(w.ext[3], a, w.st1[3], b, w.st2[3], o, f);
      }
    }
  }
}

inline int FlatOf(const Walk& w) {
  return w.ext[0] * w.ext[1] * w.ext[2] * w.ext[3];
}

// RunWalk with table shortcuts. Every table entry is produced by calling the
// exact per-element function f, so the result is identical to RunWalk(f).
//  * Row scalar: one operand is constant along the innermost axis (stride 0)
//    while the other walks it (stride 1), e.g. SQUARED_DIFFERENCE(x, mean[r])
//    or MUL(rsqrt[r], gamma). Per row, out = L_s[v] with L_s the 256-entry
//    table of f for scalar s; tables are cached by s across rows.
//  * Few-valued column vector: one operand is the same innermost vector for
//    every row (e.g. the attention mask [1x1x1x125]) and holds at most
//    kMaxColValues distinct values: one table per distinct value.
constexpr int kRowLutMinLen = 192;  // below this a 256-entry table won't pay
constexpr int kRowLutCache = 8;
constexpr int kMaxColValues = 4;
constexpr int kMaxColLen = 1024;
constexpr int kColLutMinRows = 4;

#if FAST_OPS_SELFTEST
uint32_t g_path_row = 0, g_path_col = 0, g_path_plain = 0, g_path_step = 0, g_path_npu = 0;
#endif
template <typename F>
bool TryWalkLut(const Walk& w, const int8_t* d1, const int8_t* d2, int8_t* out,
                const F& f) {
  const int n = w.ext[3];
  const int rows = w.ext[0] * w.ext[1] * w.rows2;
  // --- row scalar -----------------------------------------------------
  const bool r1 = (w.st1[3] == 0 && w.st2[3] == 1);  // input1 is the scalar
  const bool r2 = (w.st1[3] == 1 && w.st2[3] == 0);  // input2 is the scalar
  if ((r1 || r2) && n >= kRowLutMinLen) {
    int8_t luts[kRowLutCache][256];
    int keys[kRowLutCache];
    for (int k = 0; k < kRowLutCache; ++k) keys[k] = 1000;  // never an int8
    int victim = 0;
    for (int i0 = 0; i0 < w.ext[0]; ++i0) {
      for (int i1 = 0; i1 < w.ext[1]; ++i1) {
        for (int i2 = 0; i2 < w.rows2; ++i2) {
          const int8_t* a = d1 + i0 * w.st1[0] + i1 * w.st1[1] + i2 * w.st1[2];
          const int8_t* b = d2 + i0 * w.st2[0] + i1 * w.st2[1] + i2 * w.st2[2];
          int8_t* o = out + i0 * w.sto[0] + i1 * w.sto[1] + i2 * w.sto[2];
          const int s = r1 ? *a : *b;
          int slot = -1;
          for (int k = 0; k < kRowLutCache; ++k) {
            if (keys[k] == s) {
              slot = k;
              break;
            }
          }
          if (slot < 0) {
            slot = victim;
            victim = (victim + 1) % kRowLutCache;
            keys[slot] = s;
            int8_t* t = luts[slot];
            if (r1) {
              for (int v = -128; v < 128; ++v) t[v + 128] = f((int8_t)s, (int8_t)v);
            } else {
              for (int v = -128; v < 128; ++v) t[v + 128] = f((int8_t)v, (int8_t)s);
            }
          }
          const int8_t* L = luts[slot] + 128;
          const int8_t* v = r1 ? b : a;
          Map1(v, o, n, [L](int, int8_t x) -> int8_t { return L[x]; });
        }
      }
    }
#if FAST_OPS_SELFTEST
    ++g_path_row;
#endif
    return true;
  }
  // --- few-valued column vector ----------------------------------------
  const bool c1 = (w.st1[0] == 0 && w.st1[1] == 0 && w.st1[2] == 0 &&
                   w.st1[3] == 1 && w.st2[3] == 1);  // input1 is the vector
  const bool c2 = (w.st2[0] == 0 && w.st2[1] == 0 && w.st2[2] == 0 &&
                   w.st2[3] == 1 && w.st1[3] == 1);  // input2 is the vector
  if ((c1 || c2) && n <= kMaxColLen && rows >= kColLutMinRows) {
    const int8_t* vec = c1 ? d1 : d2;
    int8_t vals[kMaxColValues];
    int nvals = 0;
    uint8_t idx[kMaxColLen];
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) {
      int k = 0;
      while (k < nvals && vals[k] != vec[i]) ++k;
      if (k == nvals) {
        if (nvals == kMaxColValues) {
          ok = false;
          break;
        }
        vals[nvals++] = vec[i];
      }
      idx[i] = static_cast<uint8_t>(k);
    }
    if (ok) {
      int8_t luts[kMaxColValues][256];
      for (int k = 0; k < nvals; ++k) {
        int8_t* t = luts[k];
        if (c1) {
          for (int v = -128; v < 128; ++v) t[v + 128] = f(vals[k], (int8_t)v);
        } else {
          for (int v = -128; v < 128; ++v) t[v + 128] = f((int8_t)v, vals[k]);
        }
      }
      const int8_t* colp[kMaxColLen];
      for (int i = 0; i < n; ++i) colp[i] = luts[idx[i]] + 128;
      for (int i0 = 0; i0 < w.ext[0]; ++i0) {
        for (int i1 = 0; i1 < w.ext[1]; ++i1) {
          for (int i2 = 0; i2 < w.rows2; ++i2) {
            const int8_t* v =
                c1 ? d2 + i0 * w.st2[0] + i1 * w.st2[1] + i2 * w.st2[2]
                   : d1 + i0 * w.st1[0] + i1 * w.st1[1] + i2 * w.st1[2];
            int8_t* o = out + i0 * w.sto[0] + i1 * w.sto[1] + i2 * w.sto[2];
            Map1(v, o, n, [&colp](int i, int8_t x) -> int8_t { return colp[i][x]; });
          }
        }
      }
#if FAST_OPS_SELFTEST
      ++g_path_col;
#endif
      return true;
    }
  }
  return false;
}

// Monotone step table. g(raw) (requantize + clamp) is non-decreasing in raw:
// Srdhm(x, m) = floor((x*m + 2^30) / 2^31) with m >= 0, RoundingDivideByPOT
// and Clamp are all non-decreasing (and x << left does not overflow over the
// table's range, checked below). The raw range [rmin, rmax] is cut into at
// most kStepBuckets buckets of 2^s values. If g has the same value at a
// bucket's first value and at the next bucket's first value (or at rmax for
// the last bucket), g is constant on the whole bucket and the table stores
// it; otherwise the bucket is marked kStepExact and those elements are
// computed with g itself. Every stored value is a value of g, so the result
// is bit-identical to calling g for every element.
constexpr int kStepBuckets = 4096;
constexpr int16_t kStepExact = 0x7fff;
constexpr int kStepMinElems = 8192;

struct StepTable {
  int32_t rmin;
  int s;
  int16_t tab[kStepBuckets + 1];
};

template <typename G>
bool BuildStep(int64_t rmin, int64_t rmax, const G& g, StepTable* t) {
  if (rmin > rmax || rmin < INT32_MIN || rmax > INT32_MAX) return false;
  const int64_t span = rmax - rmin;
  int s = 0;
  while ((span >> s) >= kStepBuckets) ++s;
  const int nb = static_cast<int>(span >> s) + 1;
  t->rmin = static_cast<int32_t>(rmin);
  t->s = s;
  int32_t cur = g(static_cast<int32_t>(rmin));
  for (int i = 0; i < nb; ++i) {
    const int64_t next_start = rmin + (static_cast<int64_t>(i + 1) << s);
    const int32_t nxt = g(static_cast<int32_t>(next_start <= rmax ? next_start : rmax));
    t->tab[i] = (cur == nxt) ? static_cast<int16_t>(cur) : kStepExact;
    cur = (next_start <= rmax) ? nxt : cur;
  }
  return true;
}

// out = g(h(a, b)) over the walk, h(a, b) guaranteed within the table range.
template <typename H, typename G>
void RunWalkStep(const Walk& w, const int8_t* d1, const int8_t* d2, int8_t* out,
                 const H& h, const G& g, const StepTable& t) {
  const int16_t* tab = t.tab;
  const int32_t rmin = t.rmin;
  const int s = t.s;
  RunWalk(w, d1, d2, out, [=, &g, &h](int8_t a, int8_t b) -> int8_t {
    const int32_t raw = h(a, b);
    const int v = tab[static_cast<uint32_t>(raw - rmin) >> s];
    return static_cast<int8_t>(v != kStepExact ? v : g(raw));
  });
}

// Register-light row kernels for the common dense case (both inner strides
// 1). Kept out of line so the compiler has registers for the table bases
// instead of re-deriving stack addresses per element.
struct StepCtx {
  const int16_t* tab;
  int s;
  int32_t rmin;
  const Requant* rq;
  int32_t oo, lo, hi;
  // ADD/SUB: raw - rmin = V1[a] + V2[b] (mod 2^32), both biased by +128.
  const uint32_t* V1;
  const uint32_t* V2;
  // MUL: raw = (o1 + a) * (o2 + b).
  int32_t o1, o2;
};

__attribute__((noinline)) int8_t StepExact(const StepCtx& c, int32_t raw) {
  return static_cast<int8_t>(Clamp(c.oo + c.rq->Apply(raw), c.lo, c.hi));
}

__attribute__((noinline)) void StepRowAddLike(const StepCtx& c, const int8_t* a,
                                              const int8_t* b, int8_t* o, int n) {
  const uint32_t* V1 = c.V1 + 128;
  const uint32_t* V2 = c.V2 + 128;
  const int16_t* tab = c.tab;
  const int s = c.s;
  for (int i = 0; i < n; ++i) {
    const uint32_t u = V1[a[i]] + V2[b[i]];
    int v = tab[u >> s];
    if (__builtin_expect(v == kStepExact, 0)) {
      v = StepExact(c, static_cast<int32_t>(u + static_cast<uint32_t>(c.rmin)));
    }
    o[i] = static_cast<int8_t>(v);
  }
}

__attribute__((noinline)) void StepRowMul(const StepCtx& c, const int8_t* a,
                                          const int8_t* b, int8_t* o, int n) {
  const int16_t* tab = c.tab;
  const int s = c.s;
  const int32_t o1 = c.o1, o2 = c.o2;
  const uint32_t rmin = static_cast<uint32_t>(c.rmin);
  for (int i = 0; i < n; ++i) {
    const int32_t raw = (o1 + a[i]) * (o2 + b[i]);
    int v = tab[(static_cast<uint32_t>(raw) - rmin) >> s];
    if (__builtin_expect(v == kStepExact, 0)) v = StepExact(c, raw);
    o[i] = static_cast<int8_t>(v);
  }
}

// Runs a row kernel over every dense row of the walk; false if the walk is
// not dense (inner strides other than 1/1).
template <typename RowFn>
bool RunDenseRows(const Walk& w, const int8_t* d1, const int8_t* d2, int8_t* out,
                  const StepCtx& c, RowFn row) {
  if (w.st1[3] != 1 || w.st2[3] != 1) return false;
  for (int i0 = 0; i0 < w.ext[0]; ++i0) {
    for (int i1 = 0; i1 < w.ext[1]; ++i1) {
      for (int i2 = 0; i2 < w.rows2; ++i2) {
        row(c, d1 + i0 * w.st1[0] + i1 * w.st1[1] + i2 * w.st1[2],
            d2 + i0 * w.st2[0] + i1 * w.st2[1] + i2 * w.st2[2],
            out + i0 * w.sto[0] + i1 * w.sto[1] + i2 * w.sto[2], w.ext[3]);
      }
    }
  }
  return true;
}

// True if x << left stays inside int32 for every x in [rmin, rmax].
inline bool ShiftFits(int64_t rmin, int64_t rmax, int left) {
  const int64_t lo = rmin * (static_cast<int64_t>(1) << left);
  const int64_t hi = rmax * (static_cast<int64_t>(1) << left);
  return lo >= INT32_MIN && hi <= INT32_MAX;
}

template <typename F>
void RunWalkLut(const Walk& w, const int8_t* d1, const int8_t* d2, int8_t* out,
                const F& f) {
  if (TryWalkLut(w, d1, d2, out, f)) return;
#if FAST_OPS_SELFTEST
  ++g_path_plain;
  if (getenv("FAST_OPS_TRACE")) {
    fprintf(stderr, "plain walk ext=%d,%d,%d,%d st1=%d,%d,%d,%d st2=%d,%d,%d,%d\n",
            w.ext[0], w.ext[1], w.ext[2], w.ext[3], w.st1[0], w.st1[1], w.st1[2],
            w.st1[3], w.st2[0], w.st2[1], w.st2[2], w.st2[3]);
  }
#endif
  RunWalk(w, d1, d2, out, f);
}

// Output LUTs of ops with a single-value operand, kept per (op parameters,
// which side, value): an op whose scalar is a constant (LayerNorm's "+ eps")
// gets its table in Prepare (PrewarmScalar*) and Eval only looks up.
constexpr int kScFKey = 14;              // op family + parameters
constexpr int kScKey = kScFKey + 2;      // + side, value
constexpr int kScCache = 64;
static int32_t s_sc_key[kScCache][kScKey];
static int8_t s_sc_lut[kScCache][256];
static uint8_t s_sc_used[kScCache];
// side: 2 = operand 2 is the scalar, 1 = operand 1. Returns lut + 128 (index
// by the other operand), or nullptr: not cached and build == false, or full.
template <typename F>
static const int8_t* ScalarLut(const int32_t* fkey, int side, int8_t sv, const F& f,
                               bool build) {
  int32_t key[kScKey];
  memcpy(key, fkey, kScFKey * sizeof(int32_t));
  key[kScFKey] = side;
  key[kScFKey + 1] = sv;
  uint32_t h = 0x811C9DC5u;
  for (int i = 0; i < kScKey; ++i) h = (h ^ (uint32_t)key[i]) * 0x01000193u;
  h ^= h >> 13;
  for (int probe = 0; probe < 8; ++probe) {
    const int i = (int)((h + (uint32_t)probe) & (kScCache - 1));
    if (s_sc_used[i]) {
      if (memcmp(s_sc_key[i], key, sizeof(key)) == 0) return s_sc_lut[i] + 128;
      continue;
    }
    if (!build) return nullptr;
    int8_t* L = s_sc_lut[i];
    for (int v = -128; v < 128; ++v)
      L[v + 128] = side == 2 ? f((int8_t)v, sv) : f(sv, (int8_t)v);
    memcpy(s_sc_key[i], key, sizeof(key));
    s_sc_used[i] = 1;
    return L + 128;
  }
  return nullptr;
}

// When one operand is a single value, the op is a 256-entry function of the
// other operand: tabulate it with the exact per-element function. fkey
// (kScFKey ints identifying f) keeps the table in ScalarLut's cache.
template <typename F>
bool TryScalar(const Walk& w, const RuntimeShape& s1, const int8_t* d1,
               const RuntimeShape& s2, const int8_t* d2, int flat,
               int8_t* out, const F& f, const int32_t* fkey = nullptr) {
  int8_t lut[256];
  const int8_t* L = lut + 128;
  const bool full = (w.rows2 == w.ext[2]);
  if (fkey != nullptr) {
    const int side = (s2.FlatSize() == 1 && s1.FlatSize() == flat)   ? 2
                     : (s1.FlatSize() == 1 && s2.FlatSize() == flat) ? 1
                                                                     : 0;
    if (side != 0) {
      const int8_t sv = side == 2 ? d2[0] : d1[0];
      const int8_t* C = ScalarLut(fkey, side, sv, f, flat >= 256);
      if (C != nullptr) {
        const int8_t* v = side == 2 ? d1 : d2;
        if (full) {
          Map1(v, out, flat, [C](int, int8_t x) -> int8_t { return C[x]; });
        } else if (side == 2) {
          RunWalk(w, d1, d2, out, [C](int8_t a, int8_t) -> int8_t { return C[a]; });
        } else {
          RunWalk(w, d1, d2, out, [C](int8_t, int8_t b) -> int8_t { return C[b]; });
        }
        return true;
      }
    }
  }
  // Fewer elements than LUT entries: evaluate them directly.
  if (flat < 256 && full &&
      ((s2.FlatSize() == 1 && s1.FlatSize() == flat) ||
       (s1.FlatSize() == 1 && s2.FlatSize() == flat))) {
    const bool b_scalar = s2.FlatSize() == 1;
    const int8_t sv = b_scalar ? d2[0] : d1[0];
    const int8_t* v = b_scalar ? d1 : d2;
    for (int i = 0; i < flat; ++i) out[i] = b_scalar ? f(v[i], sv) : f(sv, v[i]);
    return true;
  }
  if (s2.FlatSize() == 1 && s1.FlatSize() == flat) {
    const int8_t bv = d2[0];
    for (int v = -128; v < 128; ++v) lut[v + 128] = f((int8_t)v, bv);
    if (full) {
      Map1(d1, out, flat, [L](int, int8_t x) -> int8_t { return L[x]; });
    } else {
      RunWalk(w, d1, d2, out, [L](int8_t a, int8_t) -> int8_t { return L[a]; });
    }
    return true;
  }
  if (s1.FlatSize() == 1 && s2.FlatSize() == flat) {
    const int8_t av = d1[0];
    for (int v = -128; v < 128; ++v) lut[v + 128] = f(av, (int8_t)v);
    if (full) {
      Map1(d2, out, flat, [L](int, int8_t x) -> int8_t { return L[x]; });
    } else {
      RunWalk(w, d1, d2, out, [L](int8_t, int8_t b) -> int8_t { return L[b]; });
    }
    return true;
  }
  return false;
}


// ---------------------------------------------------------------------------
// NPU element-wise engine offload (npu_ew.h, NPU.v NPU_EW). Each operand's
// broadcast pattern must be one the engine indexes directly: the full output
// order, the innermost vector (COL), one value per outer row (ROW) or a single
// value. The engine applies T1/T2 tables built here with the same exact
// per-input arithmetic as the CPU paths, then raw = op(x, y) and the same
// MultiplyByQuantizedMultiplier + clamp, so results are bit-identical.
constexpr int kNpuEwMinElems = 512;

struct EwPlan {
  NpuEwOperand a, b;
  int cols, n;
};

bool EwOperand(const Walk& w, const int st[4], const int8_t* d, int n, int rows,
               NpuEwOperand* o) {
  const bool row0 = w.rows2 != w.ext[2];
  const int e[4] = {w.ext[0], w.ext[1], row0 ? 1 : w.ext[2], w.ext[3]};
  const int row_st[4] = {e[1] * e[2], e[2], 1, 0};
  bool scalar = true, full = true, col = true, row = true;
  for (int i = 0; i < 4; ++i) {
    if (e[i] <= 1) continue;
    scalar = scalar && st[i] == 0;
    full = full && st[i] == w.sto[i];
    col = col && st[i] == (i == 3 ? 1 : 0);
    row = row && st[i] == row_st[i];
  }
  o->p = d;
  if (scalar) { o->mode = kNpuEwScalar; o->len = 1; return true; }
  if (full) { o->mode = kNpuEwFull; o->len = n; return true; }
  if (col) { o->mode = kNpuEwCol; o->len = e[3]; return e[3] <= NPU_EW_MAX_BUF; }
  if (row) { o->mode = kNpuEwRow; o->len = rows; return rows <= NPU_EW_MAX_BUF; }
  return false;
}

bool PlanNpuEw(const Walk& w, const int8_t* d1, const int8_t* d2, EwPlan* ep) {
  const bool row0 = w.rows2 != w.ext[2];
  if (row0 && w.ext[0] * w.ext[1] != 1) return false;  // rows not contiguous
  const int rows = w.ext[0] * w.ext[1] * w.rows2;
  ep->cols = w.ext[3];
  ep->n = rows * ep->cols;
  if (ep->n < kNpuEwMinElems || (ep->n & 3)) return false;
  return EwOperand(w, w.st1, d1, ep->n, rows, &ep->a) &&
         EwOperand(w, w.st2, d2, ep->n, rows, &ep->b);
}

// ---------------------------------------------------------------------------
// ADD / SUB / SQUARED_DIFFERENCE share the per-input rescale
//   scaled_k(x) = MBQMSmallerThanOneExp((offset_k + x) << left_shift, mult_k, shift_k)
inline int32_t ScaledInput(int8_t x, int32_t offset, int left_shift,
                           int32_t mult, int shift) {
  const int32_t v = offset + x;
  return MultiplyByQuantizedMultiplierSmallerThanOneExp(v * (1 << left_shift),
                                                        mult, shift);
}

enum class AddKind { kAdd, kSub, kSqDiff };

template <AddKind K>
inline int8_t FinishAddLikeFast(int32_t s1, int32_t s2, const Requant& rq,
                                const ArithmeticParams& p) {
  int32_t raw;
  if (K == AddKind::kAdd) {
    raw = s1 + s2;
  } else if (K == AddKind::kSub) {
    raw = s1 - s2;
  } else {
    const int32_t diff = s1 - s2;
    raw = diff * diff;
  }
  const int32_t r = rq.Apply(raw) + p.output_offset;
  return static_cast<int8_t>(
      Clamp(r, p.quantized_activation_min, p.quantized_activation_max));
}

template <AddKind K>
inline int8_t FinishAddLike(int32_t s1, int32_t s2, const ArithmeticParams& p) {
  int32_t raw;
  if (K == AddKind::kAdd) {
    raw = s1 + s2;
  } else if (K == AddKind::kSub) {
    raw = s1 - s2;
  } else {
    const int32_t diff = s1 - s2;
    raw = diff * diff;
  }
  const int32_t r = MultiplyByQuantizedMultiplierSmallerThanOneExp(
                        raw, p.output_multiplier, p.output_shift) +
                    p.output_offset;
  return static_cast<int8_t>(
      Clamp(r, p.quantized_activation_min, p.quantized_activation_max));
}

// ScaledInput() over all 256 int8 values for one input side. The table depends
// only on (offset, left_shift, multiplier, shift), i.e. on the node, so it is
// built once per distinct parameter set and kept (open-addressed hash in
// .bss; when full, the table is simply rebuilt into scratch every time).
struct SideKey {
  int32_t off, ls, mult, shift;
};
constexpr int kSideCache = 256;
static SideKey s_side_key[kSideCache];
static uint8_t s_side_used[kSideCache];
alignas(32) static int32_t s_side_tab[kSideCache][256];
alignas(32) static int32_t s_side_scratch[256];

static const int32_t* SideTable(int32_t off, int ls, int32_t mult, int shift) {
  uint32_t h = (uint32_t)off * 0x9E3779B1u ^ (uint32_t)ls * 0x85EBCA77u ^
               (uint32_t)mult * 0xC2B2AE3Du ^ (uint32_t)shift * 0x27D4EB2Fu;
  h ^= h >> 15;
  for (int probe = 0; probe < 8; ++probe) {
    const int i = (int)((h + (uint32_t)probe) & (kSideCache - 1));
    SideKey& k = s_side_key[i];
    if (s_side_used[i]) {
      if (k.off == off && k.ls == ls && k.mult == mult && k.shift == shift)
        return s_side_tab[i];
      continue;
    }
    for (int v = -128; v < 128; ++v)
      s_side_tab[i][v + 128] = ScaledInput((int8_t)v, off, ls, mult, shift);
    k.off = off; k.ls = ls; k.mult = mult; k.shift = shift;
    s_side_used[i] = 1;
    return s_side_tab[i];
  }
  for (int v = -128; v < 128; ++v)
    s_side_scratch[v + 128] = ScaledInput((int8_t)v, off, ls, mult, shift);
  return s_side_scratch;
}

// NPU element-wise tables (T1 then T2, 512 int32) kept per parameter set, so
// an op whose tables were built before hands the NPU a pointer and touches no
// table data on the CPU. key[0] tags the op family. When the cache is full,
// EwTabSlot returns nullptr and the caller builds the tables on its stack.
constexpr int kEwTabCache = 256;
constexpr int kEwTabKey = 8;
static int32_t s_ewtab_key[kEwTabCache][kEwTabKey];
static uint8_t s_ewtab_used[kEwTabCache];
alignas(32) static int32_t s_ewtab[kEwTabCache][512];

static int32_t* EwTabSlot(const int32_t (&key)[kEwTabKey], bool* fresh) {
  uint32_t h = 0x811C9DC5u;
  for (int i = 0; i < kEwTabKey; ++i) h = (h ^ (uint32_t)key[i]) * 0x01000193u;
  h ^= h >> 13;
  for (int probe = 0; probe < 8; ++probe) {
    const int i = (int)((h + (uint32_t)probe) & (kEwTabCache - 1));
    if (s_ewtab_used[i]) {
      if (memcmp(s_ewtab_key[i], key, sizeof(key)) == 0) {
        *fresh = false;
        return s_ewtab[i];
      }
      continue;
    }
    memcpy(s_ewtab_key[i], key, sizeof(key));
    s_ewtab_used[i] = 1;
    *fresh = true;
    return s_ewtab[i];
  }
  return nullptr;
}

// T1 / T2 of AddLike's NPU path: ScaledInput of each side (any K).
void FillAddLikeTables(int32_t* tab, int32_t in1_off, int32_t in1_mult, int in1_shift,
                       int32_t in2_off, int32_t in2_mult, int in2_shift, int left_shift) {
  memcpy(tab, SideTable(in1_off, left_shift, in1_mult, in1_shift), 256 * sizeof(int32_t));
  memcpy(tab + 256, SideTable(in2_off, left_shift, in2_mult, in2_shift),
         256 * sizeof(int32_t));
}

template <AddKind K>
static void AddLikeScalarKey(const ArithmeticParams& p, int32_t* k) {
  const int32_t v[kScFKey] = {10 + static_cast<int32_t>(K), p.input1_offset,
                              p.input1_multiplier, p.input1_shift, p.input2_offset,
                              p.input2_multiplier, p.input2_shift, p.left_shift,
                              p.output_offset, p.output_multiplier, p.output_shift,
                              p.quantized_activation_min, p.quantized_activation_max, 0};
  memcpy(k, v, sizeof(v));
}

template <AddKind K>
bool AddLike(const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int8_t* out) {
  Walk w;
  if (!MakeWalk(s1, s2, so, &w)) return false;
  const int flat = FlatOf(w);

  {
    EwPlan ep;
    Requant chk;
    if (PlanNpuEw(w, d1, d2, &ep) &&
        Requant::FromSmallerThanOne(p.output_multiplier, p.output_shift, &chk)) {
      // T1 / T2 = ScaledInput of each side; they do not depend on K.
      const int32_t key[kEwTabKey] = {1, p.input1_offset, p.input1_multiplier, p.input1_shift,
                                      p.input2_offset, p.input2_multiplier, p.input2_shift,
                                      p.left_shift};
      bool fresh = true;
      int32_t stack_tab[512];
      int32_t* tab = EwTabSlot(key, &fresh);
      if (tab == nullptr) tab = stack_tab;
      if (fresh) {
        FillAddLikeTables(tab, p.input1_offset, p.input1_multiplier, p.input1_shift,
                          p.input2_offset, p.input2_multiplier, p.input2_shift, p.left_shift);
      }
      const int op = K == AddKind::kAdd ? kNpuEwAdd
                     : K == AddKind::kSub ? kNpuEwSub : kNpuEwSqDiff;
      if (npu_ew_int8(op, ep.a, ep.b, ep.cols, out, ep.n, tab,
                      p.output_multiplier, p.output_shift, p.output_offset,
                      p.quantized_activation_min, p.quantized_activation_max)) {
#if FAST_OPS_SELFTEST
        ++g_path_npu;
#endif
        return true;
      }
    }
  }
  // Per-side ScaledInput tables, cached per parameter set (SideTable).
  const int32_t* const S1 =
      SideTable(p.input1_offset, p.left_shift, p.input1_multiplier, p.input1_shift) + 128;
  const int32_t* const S2 =
      SideTable(p.input2_offset, p.left_shift, p.input2_multiplier, p.input2_shift) + 128;
  auto direct = [&p, S1, S2](int8_t a, int8_t b) -> int8_t {
    return FinishAddLike<K>(S1[a], S2[b], p);
  };
  int32_t fkey[kScFKey];
  AddLikeScalarKey<K>(p, fkey);
  if (TryScalar(w, s1, d1, s2, d2, flat, out, direct, fkey)) return true;

  const int32_t* T1 = S1;
  const int32_t* T2 = S2;
  Requant rq;
  if (!Requant::FromSmallerThanOne(p.output_multiplier, p.output_shift, &rq)) {
    RunWalk(w, d1, d2, out, [&p, T1, T2](int8_t a, int8_t b) -> int8_t {
      return FinishAddLike<K>(T1[a], T2[b], p);
    });
    return true;
  }
  auto f = [&p, &rq, T1, T2](int8_t a, int8_t b) -> int8_t {
    return FinishAddLikeFast<K>(T1[a], T2[b], rq, p);
  };
  // Elements actually computed (row-0-only ops compute one row per block,
  // though flat counts them all): few of them, so no tables. Neighbouring
  // elements often repeat the same operand pair (e.g. a constant row plus the
  // attention mask): keep the last result.
  if (w.ext[0] * w.ext[1] * w.rows2 * w.ext[3] < kTableMinElems) {
    int la = 1000, lb = 1000;
    int8_t lr = 0;
    RunWalk(w, d1, d2, out, [&](int8_t a, int8_t b) -> int8_t {
      if (a != la || b != lb) {
        la = a;
        lb = b;
        lr = f(a, b);
      }
      return lr;
    });
    return true;
  }
  // Row / column tables first: filling them with f directly is cheaper than
  // building a step table (measured on the board).
  if (TryWalkLut(w, d1, d2, out, f)) return true;
  if (w.ext[0] * w.ext[1] * w.rows2 * w.ext[3] >= kStepMinElems) {
    int64_t mn1 = T1[-128], mx1 = T1[-128], mn2 = T2[-128], mx2 = T2[-128];
    for (int v = -128; v < 128; ++v) {
      mn1 = std::min<int64_t>(mn1, T1[v]);
      mx1 = std::max<int64_t>(mx1, T1[v]);
      mn2 = std::min<int64_t>(mn2, T2[v]);
      mx2 = std::max<int64_t>(mx2, T2[v]);
    }
    int64_t rmin, rmax;
    bool ok = true;
    if (K == AddKind::kAdd) {
      rmin = mn1 + mn2;
      rmax = mx1 + mx2;
    } else if (K == AddKind::kSub) {
      rmin = mn1 - mx2;
      rmax = mx1 - mn2;
    } else {
      // raw = d * d with d = T1[a] - T2[b] in [dmin, dmax]; d and d * d must
      // stay inside int32 (as they do, without overflow, in the reference).
      const int64_t dmin = mn1 - mx2, dmax = mx1 - mn2;
      const int64_t q1 = dmin * dmin, q2 = dmax * dmax;
      ok = dmin >= INT32_MIN && dmax <= INT32_MAX && q1 <= INT32_MAX &&
           q2 <= INT32_MAX;
      rmax = std::max(q1, q2);
      rmin = (dmin <= 0 && dmax >= 0) ? 0 : std::min(q1, q2);
    }
    const int32_t oo = p.output_offset;
    const int32_t lo = p.quantized_activation_min;
    const int32_t hi = p.quantized_activation_max;
    auto g = [&rq, oo, lo, hi](int32_t raw) -> int32_t {
      return Clamp(oo + rq.Apply(raw), lo, hi);
    };
    StepTable t;
    if (ok && BuildStep(rmin, rmax, g, &t)) {
      auto raw_of = [T1, T2](int8_t a, int8_t b) -> int32_t {
        if (K == AddKind::kAdd) return T1[a] + T2[b];
        if (K == AddKind::kSub) return T1[a] - T2[b];
        const int32_t d = T1[a] - T2[b];
        return d * d;
      };
#if FAST_OPS_SELFTEST
      ++g_path_step;
#endif
      if (K != AddKind::kSqDiff) {
        uint32_t v1[256], v2[256];
        for (int v = -128; v < 128; ++v) {
          // raw - rmin = (T1[a] - rmin) + (+/-T2[b]), evaluated mod 2^32;
          // the true value lies in [0, rmax - rmin], so it is exact.
          v1[v + 128] = static_cast<uint32_t>(T1[v]) - static_cast<uint32_t>(t.rmin);
          v2[v + 128] = (K == AddKind::kAdd) ? static_cast<uint32_t>(T2[v])
                                             : 0u - static_cast<uint32_t>(T2[v]);
        }
        StepCtx c;
        c.tab = t.tab;
        c.s = t.s;
        c.rmin = t.rmin;
        c.rq = &rq;
        c.oo = oo;
        c.lo = lo;
        c.hi = hi;
        c.V1 = v1;
        c.V2 = v2;
        c.o1 = c.o2 = 0;
        if (RunDenseRows(w, d1, d2, out, c, StepRowAddLike)) return true;
      }
      RunWalkStep(w, d1, d2, out, raw_of, g, t);
      return true;
    }
  }
  RunWalkLut(w, d1, d2, out, f);
  return true;
}

}  // namespace

static bool AddInt8Impl(const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int8_t* out) {
  return AddLike<AddKind::kAdd>(p, s1, d1, s2, d2, so, out);
}

static bool SubInt8Impl(const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int8_t* out) {
  return AddLike<AddKind::kSub>(p, s1, d1, s2, d2, so, out);
}

static bool SquaredDifferenceInt8Impl(const ArithmeticParams& p, const RuntimeShape& s1,
                           const int8_t* d1, const RuntimeShape& s2,
                           const int8_t* d2, const RuntimeShape& so,
                           int8_t* out) {
  return AddLike<AddKind::kSqDiff>(p, s1, d1, s2, d2, so, out);
}

// One int8 MUL element, exactly as reference_integer_ops::MulElementwise.
static inline int8_t MulOne(const ArithmeticParams& p, int8_t a, int8_t b) {
  const int32_t v1 = p.input1_offset + a;
  const int32_t v2 = p.input2_offset + b;
  const int32_t r =
      p.output_offset +
      MultiplyByQuantizedMultiplier(v1 * v2, p.output_multiplier, p.output_shift);
  return static_cast<int8_t>(
      Clamp(r, p.quantized_activation_min, p.quantized_activation_max));
}
static void MulScalarKey(const ArithmeticParams& p, int32_t* k) {
  const int32_t v[kScFKey] = {20, p.input1_offset, p.input2_offset, p.output_offset,
                              p.output_multiplier, p.output_shift,
                              p.quantized_activation_min, p.quantized_activation_max,
                              0, 0, 0, 0, 0, 0};
  memcpy(k, v, sizeof(v));
}

static bool MulInt8Impl(const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int8_t* out) {
  Walk w;
  if (!MakeWalk(s1, s2, so, &w)) return false;
  const int flat = FlatOf(w);
  auto f = [&p](int8_t a, int8_t b) -> int8_t { return MulOne(p, a, b); };
  {
    EwPlan ep;
    Requant chk;
    if (PlanNpuEw(w, d1, d2, &ep) &&
        Requant::FromShift(p.output_multiplier, p.output_shift, &chk)) {
      const int32_t key[kEwTabKey] = {2, p.input1_offset, p.input2_offset, 0, 0, 0, 0, 0};
      bool fresh = true;
      int32_t stack_tab[512];
      int32_t* tab = EwTabSlot(key, &fresh);
      if (tab == nullptr) tab = stack_tab;
      if (fresh) {
        for (int v = -128; v < 128; ++v) {
          tab[v + 128] = p.input1_offset + v;
          tab[256 + v + 128] = p.input2_offset + v;
        }
      }
      if (npu_ew_int8(kNpuEwMul, ep.a, ep.b, ep.cols, out, ep.n, tab,
                      p.output_multiplier, p.output_shift, p.output_offset,
                      p.quantized_activation_min, p.quantized_activation_max)) {
#if FAST_OPS_SELFTEST
        ++g_path_npu;
#endif
        return true;
      }
    }
  }
  int32_t fkey[kScFKey];
  MulScalarKey(p, fkey);
  if (TryScalar(w, s1, d1, s2, d2, flat, out, f, fkey)) return true;
  Requant rq;
  if (!Requant::FromShift(p.output_multiplier, p.output_shift, &rq)) {
    RunWalk(w, d1, d2, out, f);
    return true;
  }
  const int32_t o1 = p.input1_offset, o2 = p.input2_offset;
  const int32_t oo = p.output_offset;
  const int32_t lo = p.quantized_activation_min, hi = p.quantized_activation_max;
  auto fm = [=, &rq](int8_t a, int8_t b) -> int8_t {
    const int32_t r = oo + rq.Apply((o1 + a) * (o2 + b));
    return static_cast<int8_t>(Clamp(r, lo, hi));
  };
  if (w.ext[0] * w.ext[1] * w.rows2 * w.ext[3] < kTableMinElems) {  // as in AddLike
    int la = 1000, lb = 1000;
    int8_t lr = 0;
    RunWalk(w, d1, d2, out, [&](int8_t a, int8_t b) -> int8_t {
      if (a != la || b != lb) {
        la = a;
        lb = b;
        lr = fm(a, b);
      }
      return lr;
    });
    return true;
  }
  if (TryWalkLut(w, d1, d2, out, fm)) return true;
  if (w.ext[0] * w.ext[1] * w.rows2 * w.ext[3] >= kStepMinElems) {
    const int64_t c4[4] = {(int64_t)(o1 - 128) * (o2 - 128), (int64_t)(o1 - 128) * (o2 + 127),
                           (int64_t)(o1 + 127) * (o2 - 128), (int64_t)(o1 + 127) * (o2 + 127)};
    const int64_t rmin = std::min(std::min(c4[0], c4[1]), std::min(c4[2], c4[3]));
    const int64_t rmax = std::max(std::max(c4[0], c4[1]), std::max(c4[2], c4[3]));
    auto g = [&rq, oo, lo, hi](int32_t raw) -> int32_t {
      return Clamp(oo + rq.Apply(raw), lo, hi);
    };
    StepTable t;
    if (ShiftFits(rmin, rmax, rq.left) && BuildStep(rmin, rmax, g, &t)) {
#if FAST_OPS_SELFTEST
      ++g_path_step;
#endif
      auto raw_of = [o1, o2](int8_t a, int8_t b) -> int32_t {
        return (o1 + a) * (o2 + b);
      };
      StepCtx c;
      c.tab = t.tab;
      c.s = t.s;
      c.rmin = t.rmin;
      c.rq = &rq;
      c.oo = oo;
      c.lo = lo;
      c.hi = hi;
      c.V1 = c.V2 = nullptr;
      c.o1 = o1;
      c.o2 = o2;
      if (RunDenseRows(w, d1, d2, out, c, StepRowMul)) return true;
      RunWalkStep(w, d1, d2, out, raw_of, g, t);
      return true;
    }
  }
  RunWalkLut(w, d1, d2, out, fm);
  return true;
}

// ---------------------------------------------------------------------------
// Exact sum of n int8 values. Word-aligned rows are summed four bytes at a
// time: u = x + 128 (x ^ 0x80 per byte) split into two 16-bit lane pairs;
// each lane gains at most 255 per word, so up to 256 words fit in a lane.
inline int32_t RowSum(const int8_t* x, int n) {
  int32_t sum = 0;
  int c = 0;
  if ((reinterpret_cast<uintptr_t>(x) & 3) == 0) {
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(x);
    int words = n >> 2;
    while (words > 0) {
      const int chunk = words < 256 ? words : 256;
      uint32_t even = 0, odd = 0;
      for (int k = 0; k < chunk; ++k) {
        const uint32_t u = wp[k] ^ 0x80808080u;
        even += u & 0x00ff00ffu;
        odd += (u >> 8) & 0x00ff00ffu;
      }
      const int32_t usum = static_cast<int32_t>((even & 0xffffu) + (even >> 16) +
                                                (odd & 0xffffu) + (odd >> 16));
      sum += usum - 128 * 4 * chunk;
      wp += chunk;
      words -= chunk;
    }
    c = n & ~3;
  }
  for (; c < n; ++c) sum += x[c];
  return sum;
}

#if !defined(NPU_CP_DISABLE)
// Row sums from the copy engine's RUN_SUM mode, read back from DDR.
alignas(32) static int32_t s_mean_sums[1024];
#endif

// ---------------------------------------------------------------------------
// MEAN finalize without soft-float (rv32im has no FPU: one float row costs
// ~1.9 K cycles, 125 rows per MEAN). TFLM computes, in float,
//   t = round((float)sum / depth * scale + bias) + out_zp, clamped to int8.
// With depth a power of two sum / depth is exact, so the exact real value is
//   r = sum * scale / depth + bias,
// computable exactly in int64 fixed point from the floats' mantissas and
// exponents. The two float roundings (product, then sum) move the value by at
// most 2^-24 |sum * scale / depth| + 2^-24 |t1 + bias| <= 2^-23 (|t1| + |r|).
// If r is farther than that (plus the fixed-point floor errors) from every
// k + 0.5, the float value rounds to the same integer as r, so the result is
// round(r) exactly; otherwise (rare) the caller runs the float code.
struct MeanFinishFast {
  static constexpr int kF = 24;  // fractional bits
  bool ok = false;
  int32_t ms = 0;  // scale mantissa (signed)
  int sh1 = 0;     // sum * ms << sh1 (or >> -sh1) = sum * scale / depth
  int64_t t2 = 0;  // bias in fixed point
  int32_t zp = 0;

  static bool Decompose(float f, int32_t* m, int* e) {
    uint32_t b;
    memcpy(&b, &f, 4);
    int ex = (b >> 23) & 255;
    uint32_t fr = b & 0x7FFFFFu;
    if (ex == 255) return false;
    if (ex == 0) {
      if (fr == 0) { *m = 0; *e = 0; return true; }
      ex = 1;
    } else {
      fr |= 0x800000u;
    }
    *m = (b >> 31) ? -(int32_t)fr : (int32_t)fr;
    *e = ex - 150;
    return true;
  }
  static int64_t Shift(int64_t v, int sh) { return sh >= 0 ? v * ((int64_t)1 << sh) : v >> -sh; }

  MeanFinishFast(int depth, float scale, float bias, int32_t out_zp) {
    if (depth <= 0 || (depth & (depth - 1)) || depth > (1 << 16)) return;
    int lg = 0;
    while ((1 << lg) < depth) ++lg;
    int es, eb;
    int32_t mb;
    if (!Decompose(scale, &ms, &es) || !Decompose(bias, &mb, &eb)) return;
    sh1 = es - lg + kF;
    const int sh2 = eb + kF;
    // |sum * ms| < 2^(17+24); keep every term below 2^61.
    if (sh1 > 20 || sh1 < -60 || sh2 > 36 || sh2 < -60) return;
    t2 = Shift(mb, sh2);
    zp = out_zp;
    ok = true;
  }
  // true and *out = the int8 result, or false when r is too close to a tie.
  bool Eval(int32_t sum, int8_t* out) const {
    const int64_t t1 = Shift((int64_t)sum * ms, sh1);
    const int64_t r = t1 + t2;
    const int64_t at1 = t1 < 0 ? -t1 : t1, ar = r < 0 ? -r : r;
    const int64_t margin = ((at1 + ar) >> 23) + 8;
    const int64_t half = (int64_t)1 << (kF - 1);
    const int64_t n = (r + half) >> kF;          // nearest integer (floor of r + 0.5)
    const int64_t lo = r - ((n << kF) - half);   // distance to n - 0.5
    const int64_t hi = ((n << kF) + half) - r;   // distance to n + 0.5
    if (lo <= margin || hi <= margin) return false;
    int64_t v = n + zp;
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    *out = (int8_t)v;
    return true;
  }
};

// The reference's finish of a quantized int8 mean (QuantizedMeanOrSum).
static int8_t MeanRefFinish(int32_t sum, int depth, float scale, float bias, int32_t out_zp) {
  float float_mean = static_cast<float>(sum) / static_cast<float>(depth);
  float result = tflite::TfLiteMin(
      tflite::TfLiteRound(float_mean * scale + bias) + out_zp,
      static_cast<float>(std::numeric_limits<int8_t>::max()));
  result = tflite::TfLiteMax(
      result, static_cast<float>(std::numeric_limits<int8_t>::min()));
  return static_cast<int8_t>(result);
}

// MeanRefFinish is non-decreasing in sum (scale > 0; every float step is
// monotonic), so it is a step function: thr[j] = the smallest row sum whose
// output is >= j - 128 (thr[0] = the smallest sum; hi + 1 when no sum
// reaches it). The output is then (largest j with sum >= thr[j]) - 128: an
// 8-step search. Built in Prepare (PrewarmMeanInt8), per parameter set.
struct MeanThr {
  int32_t depth, zp;
  uint32_t scale_bits, bias_bits;
  int32_t thr[256];
  // Estimate of j (as in thr): j0 + (((sum - c0) * emul) >> eshift), 32-bit:
  // c0 = thr[j0] is a transition inside the unclamped range, emul ~
  // scale / depth << eshift. MeanThrEval then corrects it against thr.
  int32_t c0, j0, emul, eshift;
};
constexpr int kMeanThrCache = 64;
static MeanThr s_mthr[kMeanThrCache];
static uint8_t s_mthr_used[kMeanThrCache];
static const MeanThr* MeanThrFor(int depth, float scale, float bias, int32_t zp, bool build) {
  if (!(scale > 0.0f) || depth <= 0 || depth > (1 << 16)) return nullptr;
  uint32_t sb, bb;
  memcpy(&sb, &scale, 4);
  memcpy(&bb, &bias, 4);
  uint32_t h = 0x811C9DC5u;
  h = (h ^ (uint32_t)depth) * 0x01000193u;
  h = (h ^ (uint32_t)zp) * 0x01000193u;
  h = (h ^ sb) * 0x01000193u;
  h = (h ^ bb) * 0x01000193u;
  h ^= h >> 13;
  for (int probe = 0; probe < 8; ++probe) {
    const int i = (int)((h + (uint32_t)probe) & (kMeanThrCache - 1));
    MeanThr& m = s_mthr[i];
    if (s_mthr_used[i]) {
      if (m.depth == depth && m.zp == zp && m.scale_bits == sb && m.bias_bits == bb) return &m;
      continue;
    }
    if (!build) return nullptr;
    const int32_t lo = -128 * depth, hi = 127 * depth;
    auto F = [&](int32_t sum) -> int { return MeanRefFinish(sum, depth, scale, bias, zp); };
    m.thr[0] = lo;
    int32_t prev = lo;
    for (int j = 1; j < 256; ++j) {
      const int v = j - 128;
      // smallest s in [prev, hi] with F(s) >= v, or hi + 1
      int32_t c;
      if (F(hi) < v) {
        c = hi + 1;
      } else {
        // estimate, then settle with the exact function
        const double est = (static_cast<double>(v) - zp - 0.5 - bias) * depth / scale;
        c = est <= prev ? prev : est >= hi ? hi : static_cast<int32_t>(std::ceil(est));
        int steps = 0;
        while (c > prev && F(c - 1) >= v && ++steps < 16) --c;
        while (F(c) < v && ++steps < 32) ++c;
        if (steps >= 16 || (c > prev && F(c - 1) >= v) || F(c) < v) {
          int32_t a = prev, b = hi;  // binary search: F(b) >= v
          while (a < b) {
            const int32_t mid = a + (b - a) / 2;
            if (F(mid) >= v) b = mid; else a = mid + 1;
          }
          c = a;
        }
      }
      m.thr[j] = c;
      prev = c > hi ? hi : c;
    }
    {
      // j(sum) ~ j0 + (sum - c0) * scale / depth around a reachable
      // transition c0 = thr[j0] (the middle one); |sum - c0| <= 255 * depth,
      // so |(sum - c0) * emul| < 2^31 needs emul < 2^31 / (256 * depth).
      int jf = -1, jl = -1;
      for (int j = 1; j < 256; ++j) {
        if (m.thr[j] > lo && m.thr[j] <= hi) {
          if (jf < 0) jf = j;
          jl = j;
        }
      }
      const double r = static_cast<double>(scale) / depth;
      const double lim = 2147483647.0 / (256.0 * depth);
      int f = 30;
      while (f > 0 && r * std::ldexp(1.0, f) >= lim) --f;
      m.eshift = f;
      if (jf < 0) {  // one output for every sum
        m.j0 = 0;
        while (m.j0 < 255 && lo >= m.thr[m.j0 + 1]) ++m.j0;
        m.c0 = lo;
        m.emul = 0;
      } else {
        m.j0 = (jf + jl) / 2;
        m.c0 = m.thr[m.j0];
        m.emul = static_cast<int32_t>(r * std::ldexp(1.0, f));  // estimate only
      }
    }
    m.depth = depth;
    m.zp = zp;
    m.scale_bits = sb;
    m.bias_bits = bb;
    s_mthr_used[i] = 1;
    return &m;
  }
  return nullptr;
}
static inline int8_t MeanThrEval(const MeanThr& m, int32_t sum) {
  int j = m.j0 + (((sum - m.c0) * m.emul) >> m.eshift);
  j = j < 0 ? 0 : j > 255 ? 255 : j;
  // exact: the largest j with sum >= thr[j] (thr[0] = the smallest sum)
  while (j < 255 && sum >= m.thr[j + 1]) ++j;
  while (j > 0 && sum < m.thr[j]) --j;
  return static_cast<int8_t>(j - 128);
}

static bool MeanInt8Impl(const int8_t* in, const int* in_dims, int in_ndims,
              const int* axis, int num_axis, int8_t* out, bool quantized,
              int32_t in_zp, float in_scale, int32_t out_zp, float out_scale) {
  if (num_axis != 1 || in_ndims < 1) return false;
  int ax = axis[0];
  if (ax < 0) ax += in_ndims;
  if (ax != in_ndims - 1) return false;
  const int depth = in_dims[in_ndims - 1];
  if (depth <= 0) return false;
  int rows = 1;
  for (int i = 0; i < in_ndims - 1; ++i) rows *= in_dims[i];

  // Same finalization as reference_ops::Mean / QuantizedMeanOrSum.
  const float scale = in_scale / out_scale;
  const float bias = -in_zp * scale;
  // [CLS] skipping: only index 0 of the second-to-last axis is consumed.
  const int row_period =
      (cls_skip::Row0Only() && in_ndims >= 2) ? in_dims[in_ndims - 2] : 1;
  const MeanFinishFast fin(depth, scale, bias, out_zp);
  const MeanThr* const mthr = quantized ? MeanThrFor(depth, scale, bias, out_zp, false) : nullptr;
#if FAST_OPS_SELFTEST
  if (mthr != nullptr) {  // every possible row sum, against the reference finish
    static long s_thr_checked = 0, s_thr_calls = 0;
    for (int32_t sum = -128 * depth; sum <= 127 * depth; ++sum) {
      if (MeanThrEval(*mthr, sum) != MeanRefFinish(sum, depth, scale, bias, out_zp)) {
        fprintf(stderr, "FAST_OPS MISMATCH MEAN thr sum=%d\n", (int)sum);
        abort();
      }
      ++s_thr_checked;
    }
    if (++s_thr_calls % 34 == 0)
      fprintf(stderr, "MEAN thr self-test: %ld calls, %ld sums\n", s_thr_calls, s_thr_checked);
  }
#endif
#if FAST_OPS_SELFTEST
  if (quantized && fin.ok) {  // every possible row sum, against TFLM's float code
    static long s_fast = 0, s_slow = 0, s_calls = 0;
    for (int32_t sum = -128 * depth; sum <= 127 * depth; ++sum) {
      float float_mean = static_cast<float>(sum) / static_cast<float>(depth);
      float result = tflite::TfLiteMin(
          tflite::TfLiteRound(float_mean * scale + bias) + out_zp,
          static_cast<float>(std::numeric_limits<int8_t>::max()));
      result = tflite::TfLiteMax(
          result, static_cast<float>(std::numeric_limits<int8_t>::min()));
      const int8_t ref = static_cast<int8_t>(result);
      int8_t v;
      if (fin.Eval(sum, &v)) {
        if (v != ref) {
          fprintf(stderr, "FAST_OPS MISMATCH MEAN finish sum=%d fast=%d ref=%d\n",
                  (int)sum, v, ref);
          abort();
        }
        ++s_fast;
      } else {
        ++s_slow;
      }
    }
    if (++s_calls % 34 == 0)
      fprintf(stderr, "MEAN finish self-test: %ld calls, %ld exact-int, %ld float fallback\n",
              s_calls, s_fast, s_slow);
  }
#endif
  auto finish = [&](int r, int32_t sum) {
    if (mthr != nullptr) {
      out[r] = MeanThrEval(*mthr, sum);
    } else if (!quantized) {
      out[r] = static_cast<int8_t>(sum / static_cast<int32_t>(depth));
    } else if (fin.ok && fin.Eval(sum, &out[r])) {
      // exact integer path (MeanFinishFast)
    } else {
      float float_mean =
          static_cast<float>(sum) / static_cast<float>(depth);
      float result = tflite::TfLiteMin(
          tflite::TfLiteRound(float_mean * scale + bias) + out_zp,
          static_cast<float>(std::numeric_limits<int8_t>::max()));
      result = tflite::TfLiteMax(
          result, static_cast<float>(std::numeric_limits<int8_t>::min()));
      out[r] = static_cast<int8_t>(result);
    }
  };
#if !defined(NPU_CP_DISABLE)
  // Row sums on the NPU (RUN_SUM): the rows that are needed, every
  // row_period-th one, are rows of depth bytes at pitch depth * row_period.
  {
    const int step = row_period > 1 ? row_period : 1;
    const int nrows = (rows + step - 1) / step;
    bool ok = true;
    for (int k0 = 0; k0 < nrows && ok; k0 += 1024) {
      const int n = nrows - k0 < 1024 ? nrows - k0 : 1024;
      const uint64_t pm0 = SM_T();
      ok = npu_cp_rowsum(in + static_cast<size_t>(k0) * step * depth, depth, n,
                         static_cast<uint32_t>(step * depth), s_mean_sums);
      const uint64_t pm1 = SM_T();
      if (ok && mthr != nullptr) {
#if defined(HOST_SIM) && defined(MEANEST_PROBE)
        {
          static long calls = 0, rows = 0, steps = 0;
          for (int k = 0; k < n; ++k) {
            const int32_t sum = s_mean_sums[k];
            int j = mthr->j0 + (((sum - mthr->c0) * mthr->emul) >> mthr->eshift);
            j = j < 0 ? 0 : j > 255 ? 255 : j;
            const int j_in = j;
            while (j < 255 && sum >= mthr->thr[j + 1]) ++j;
            while (j > 0 && sum < mthr->thr[j]) --j;
            steps += j > j_in ? j - j_in : j_in - j;
            ++rows;
          }
          if (++calls % 34 == 1) fprintf(stderr, "MEANEST calls=%ld rows=%ld steps=%ld\n", calls, rows, steps);
        }
#endif
        int8_t* o = out + static_cast<size_t>(k0) * step;
        for (int k = 0; k < n; ++k, o += step) *o = MeanThrEval(*mthr, s_mean_sums[k]);
      } else if (ok) {
        for (int k = 0; k < n; ++k) finish((k0 + k) * step, s_mean_sums[k]);
      }
#if NPU_OP_PROFILE
      g_sm_mean_prof[4] += pm1 - pm0; g_sm_mean_prof[5] += SM_T() - pm1;
#endif
      (void)pm0; (void)pm1;
    }
    if (ok) return true;   // a refused chunk: the CPU loop below redoes every row
  }
#endif
  // every row_period-th row (no division: this CPU's divider is slow)
  for (int r = 0; r < rows; r += (row_period > 1 ? row_period : 1)) {
    finish(r, RowSum(in + r * depth, depth));
  }
  return true;
}

// ---------------------------------------------------------------------------
// Softmax tables per (input_multiplier, input_left_shift, diff_min):
// exp_raw[d] / acc[d] for input_diff = -d (d = max_in_row - x, 0..255).
// Entries with input_diff < diff_min are 0: they add nothing to the sum and
// give unsat_output = 0, i.e. an output of -128, exactly like the reference's
// "else" branch.
struct SmTables {
  int32_t mult, shift, diff_min;
  int32_t acc[256], exp_raw[256];  // contiguous, in the NPU's table order
};
static SmTables* SmTablesFor(int32_t mult, int32_t shift, int32_t diff_min) {
  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;
  constexpr int kSmCache = 16;
  static SmTables s_sm[kSmCache];
  static int s_sm_n[2];  // [0] = entries in use (array: kept out of .sbss)
  static SmTables s_sm_scratch;
  for (int i = 0; i < s_sm_n[0]; ++i)
    if (s_sm[i].mult == mult && s_sm[i].shift == shift && s_sm[i].diff_min == diff_min)
      return &s_sm[i];
  SmTables* tb = s_sm_n[0] < kSmCache ? &s_sm[s_sm_n[0]++] : &s_sm_scratch;
  tb->mult = mult;
  tb->shift = shift;
  tb->diff_min = diff_min;
  for (int d = 0; d < 256; ++d) {
    const int32_t input_diff = -d;
    if (input_diff >= diff_min) {
      const int32_t rescaled =
          tflite::MultiplyByQuantizedMultiplierGreaterThanOne(input_diff, mult, shift);
      const FixedPoint0 e =
          gemmlowp::exp_on_negative_values(FixedPointScaledDiff::FromRaw(rescaled));
      tb->exp_raw[d] = e.raw();
      tb->acc[d] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
    } else {
      tb->exp_raw[d] = 0;
      tb->acc[d] = 0;
    }
  }
  return tb;
}

static bool SoftmaxInt8Impl(const tflite::SoftmaxParams& params,
                 const RuntimeShape& in_shape, const int8_t* in,
                 const RuntimeShape& out_shape, int8_t* out) {
  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff =
      gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  using FixedPointAccum = gemmlowp::FixedPoint<int32_t, kAccumulationIntegerBits>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;

  const int trailing_dim = in_shape.DimensionsCount() - 1;
  const int outer_size =
      tflite::MatchingFlatSizeSkipDim(in_shape, trailing_dim, out_shape);
  const int depth =
      tflite::MatchingDim(in_shape, trailing_dim, out_shape, trailing_dim);

  uint64_t sm_t0 = SM_T();
  // The tables depend only on (input_multiplier, input_left_shift, diff_min),
  // i.e. on the node: built once per parameter set and kept (SmTablesFor;
  // the kernel's Prepare already built them, see PrewarmSoftmaxTables).
  SmTables* const tb =
      SmTablesFor(params.input_multiplier, params.input_left_shift, params.diff_min);
  int32_t* const exp_raw = tb->exp_raw;
  int32_t* const acc = tb->acc;

  uint64_t sm_t1 = SM_T(), sm_rows = 0, sm_out = 0;
  // [CLS] skipping: only index 0 of the second-to-last axis is consumed.
  const int row_period = (cls_skip::Row0Only() && trailing_dim >= 1)
                             ? in_shape.Dims(trailing_dim - 1)
                             : 1;
#if !defined(NPU_SM_DISABLE)
  // NPU softmax row engine: max / sum and the output stage in hardware, the
  // reciprocal (GetReciprocal) on the CPU, per row.
  if (depth >= 1 && depth <= NPU_SM_MAX_D && outer_size > 0) {
    // Row-0-only: maintain just the rows that are used (per row, below).
    const int cache_bytes = row_period > 1 ? 0 : outer_size * depth;
    npu_sm_begin(acc, exp_raw, in, cache_bytes, out, cache_bytes);
    int32_t memo_sum = 0, memo_sc = 0;
    int memo_bits = 0;
    bool memo_ok = false;
    // every row_period-th row (no division: this CPU's divider is slow)
    const int row_step = row_period > 1 ? row_period : 1;
    for (int i = 0; i < outer_size; i += row_step) {
      const int8_t* x = in + i * depth;
      int8_t* y = out + i * depth;
      if (row_period > 1) npu_sm_row_cache(x, y, depth);
      const uint64_t pr0 = SM_T();
      const int32_t sum_raw = static_cast<int32_t>(npu_sm_stats(x, depth));
      const uint64_t pr1 = SM_T();
      int num_bits_over_unit;
      // sum_raw >= exp(0) > 0: the inlined exact copy (fast_recip.h). It
      // depends on sum_raw alone, and neighbouring rows often have the same
      // sum (identical rows), so the last result is kept.
      int32_t sc;
      if (memo_ok && sum_raw == memo_sum) {
        sc = memo_sc;
        num_bits_over_unit = memo_bits;
      } else {
        sc = sum_raw > 0 ? fast_recip::GetReciprocal(sum_raw, kAccumulationIntegerBits,
                                                     &num_bits_over_unit)
                         : tflite::GetReciprocal(sum_raw, kAccumulationIntegerBits,
                                                 &num_bits_over_unit);
        memo_sum = sum_raw;
        memo_sc = sc;
        memo_bits = num_bits_over_unit;
        memo_ok = true;
      }
      const int out_shift = num_bits_over_unit + 31 - 8;
      const uint64_t pr2 = SM_T();
      if (sc >= 0 && out_shift >= 0 && out_shift <= 31) {
        npu_sm_out(y, sc, out_shift);
#if NPU_OP_PROFILE
        g_sm_mean_prof[0] += pr1 - pr0; g_sm_mean_prof[1] += pr2 - pr1;
        g_sm_mean_prof[2] += SM_T() - pr2; g_sm_mean_prof[3]++;
#endif
        continue;
      }
      (void)pr0; (void)pr1; (void)pr2;
      // Not the hardware's (non-negative) case: this row on the CPU.
      int32_t max_in_row = std::numeric_limits<int8_t>::min();
      for (int c = 0; c < depth; ++c) max_in_row = std::max<int32_t>(max_in_row, x[c]);
      const FixedPoint0 shifted_scale = FixedPoint0::FromRaw(sc);
      for (int c = 0; c < depth; ++c) {
        const FixedPoint0 e = FixedPoint0::FromRaw(exp_raw[max_in_row - x[c]]);
        const int32_t unsat =
            gemmlowp::RoundingDivideByPOT((shifted_scale * e).raw(), out_shift);
        y[c] = static_cast<int8_t>(Clamp(unsat - 128, -128, 127));
      }
      npu_sm_cpu_row_done(y, depth);
    }
#if NPU_OP_PROFILE
    g_softmax_prof[1] += SM_T() - sm_t1;
#endif
    return true;
  }
#endif
  uint32_t stamp[256];
  int8_t memo[256];
  uint32_t stamp_id = 0;
  for (int d = 0; d < 256; ++d) stamp[d] = 0;

  for (int i = 0; i < outer_size; i += (row_period > 1 ? row_period : 1)) {
    const int8_t* x = in + i * depth;
    int8_t* y = out + i * depth;
    int32_t max_in_row = std::numeric_limits<int8_t>::min();
    for (int c = 0; c < depth; ++c) max_in_row = std::max<int32_t>(max_in_row, x[c]);

    FixedPointAccum sum_of_exps = FixedPointAccum::Zero();
    for (int c = 0; c < depth; ++c) {
      sum_of_exps = sum_of_exps + FixedPointAccum::FromRaw(acc[max_in_row - x[c]]);
    }
    int num_bits_over_unit;
    const FixedPoint0 shifted_scale = FixedPoint0::FromRaw(tflite::GetReciprocal(
        sum_of_exps.raw(), kAccumulationIntegerBits, &num_bits_over_unit));
    const int out_shift = num_bits_over_unit + 31 - 8;
    uint64_t sm_r = SM_T();
    if (shifted_scale.raw() >= 0 && out_shift >= 0 && out_shift <= 31) {
      // (shifted_scale * e).raw() is SaturatingRoundingDoublingHighMul and
      // both operands are >= 0, so Srdhm() is exact; RoundingDivideByPOT is
      // expanded branch-free with the same mask/threshold rule.
      const int32_t sc = shifted_scale.raw();
      const int32_t mask =
          static_cast<int32_t>((static_cast<int64_t>(1) << out_shift) - 1);
      const int32_t half = mask >> 1;
      // The output only depends on d = max_in_row - x[c] (0..255) within a
      // row: memoise per d (stamp = row id), computing each distinct d once.
      ++stamp_id;
      for (int c = 0; c < depth; ++c) {
        const int d = max_in_row - x[c];
        if (stamp[d] != stamp_id) {
          stamp[d] = stamp_id;
          const int32_t h = Srdhm(exp_raw[d], sc);
          const int32_t unsat =
              (h >> out_shift) + ((h & mask) > (half + (h < 0 ? 1 : 0)) ? 1 : 0);
          memo[d] = static_cast<int8_t>(Clamp(unsat - 128, -128, 127));
        }
        y[c] = memo[d];
      }
      sm_out += SM_T() - sm_r;
      continue;
    }
    for (int c = 0; c < depth; ++c) {
      const FixedPoint0 e = FixedPoint0::FromRaw(exp_raw[max_in_row - x[c]]);
      const int32_t unsat =
          gemmlowp::RoundingDivideByPOT((shifted_scale * e).raw(), out_shift);
      y[c] = static_cast<int8_t>(Clamp(unsat - 128, -128, 127));
    }
  }
#if NPU_OP_PROFILE
  const uint64_t sm_t2 = SM_T();
  g_softmax_prof[0] += sm_t1 - sm_t0;
  g_softmax_prof[1] += (sm_t2 - sm_t1) - sm_out;
  g_softmax_prof[2] += sm_out;
#endif
  (void)sm_t0; (void)sm_t1; (void)sm_rows; (void)sm_out;
  return true;
}


// ---------------------------------------------------------------------------
// Public entry points. With FAST_OPS_SELFTEST (host_sim build) every call is
// re-run through the TFLM reference kernel and compared byte by byte.
#if FAST_OPS_SELFTEST
namespace {
uint32_t g_checked = 0;
void CheckHelpersOnce() {
  static bool done = false;
  if (done) return;
  done = true;
  uint32_t r = 777;
  auto next = [&r]() { r = r * 1664525u + 1013904223u; return r; };
  const int32_t edge[] = {0, 1, -1, 2, -2, (1 << 30), -(1 << 30), INT32_MAX,
                          INT32_MIN, INT32_MIN + 1, (1 << 30) - 1, 12345, -12345};
  for (int i = 0; i < 4000000; ++i) {
    int32_t a = (i < 169) ? edge[i % 13] : (int32_t)next();
    int32_t b = (i < 169) ? edge[(i / 13) % 13] : (int32_t)(next() >> 1);
    if (b < 0) b = -(b + 1);
    if ((i & 3) == 1) a >>= (next() & 31);
    if (Srdhm(a, b) != gemmlowp::SaturatingRoundingDoublingHighMul(a, b)) {
      fprintf(stderr, "Srdhm mismatch a=%d b=%d\n", a, b);
      abort();
    }
    const int shift = (int)(next() % 40) - 31;  // -31..8
    Requant rq;
    if (shift <= 30 && Requant::FromShift(b, shift, &rq)) {
      int32_t x = (int32_t)next() >> (next() & 31);
      if (shift > 0) x >>= shift + 1;  // keep x << shift in range
      if (rq.Apply(x) != MultiplyByQuantizedMultiplier(x, b, shift)) {
        fprintf(stderr, "Requant mismatch x=%d m=%d s=%d\n", x, b, shift);
        abort();
      }
    }
  }
  fprintf(stderr, "fast_ops: Srdhm/Requant helpers match gemmlowp on 4M cases\n");
}
// Under [CLS] skipping only index 0 of the output's second-to-last axis is
// produced; g_cmp_last / g_cmp_rows describe that axis for Compare().
int g_cmp_last = 1;
int g_cmp_rows = 1;
void SetCompareShape(const RuntimeShape& so) {
  const int nd = so.DimensionsCount();
  g_cmp_last = nd >= 1 ? so.Dims(nd - 1) : 1;
  g_cmp_rows = (cls_skip::Row0Only() && nd >= 2) ? so.Dims(nd - 2) : 1;
  if (g_cmp_last < 1) g_cmp_last = 1;
}
void Compare(const char* op, const int8_t* fast, const int8_t* ref, int n) {
  CheckHelpersOnce();
  for (int i = 0; i < n; ++i) {
    if (g_cmp_rows > 1 && (i / g_cmp_last) % g_cmp_rows != 0) continue;
    if (fast[i] != ref[i]) {
      fprintf(stderr, "FAST_OPS MISMATCH %s at %d/%d: fast=%d ref=%d\n", op, i, n,
              fast[i], ref[i]);
      abort();
    }
  }
  ++g_checked;
}
int8_t g_ref[1 << 20];
int8_t g_fast[1 << 20];
int8_t g_rnd1[1 << 20];
int8_t g_rnd2[1 << 20];
uint32_t g_lcg = 12345;
// Random int8 data with extra weight on the extremes -128 / 127.
void Fill(int8_t* d, int n) {
  for (int i = 0; i < n; ++i) {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const uint32_t r = g_lcg >> 8;
    d[i] = (r & 7) == 0 ? -128 : (r & 7) == 1 ? 127 : (int8_t)(r >> 3);
  }
}
inline int8_t SquaredDifferenceRef(int8_t x, int8_t y,
                                   const ArithmeticParams& params) {
  // Copy of micro/kernels/squared_difference.cc SquaredDifference (int8).
  const int32_t input1_val = params.input1_offset + x;
  const int32_t input2_val = params.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << params.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << params.left_shift);
  const int32_t scaled_input1_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input1_val, params.input1_multiplier, params.input1_shift);
  const int32_t scaled_input2_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input2_val, params.input2_multiplier, params.input2_shift);
  const int32_t raw_diff = scaled_input1_val - scaled_input2_val;
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          squared_raw_diff, params.output_multiplier, params.output_shift) +
      params.output_offset;
  const int32_t clamped_output =
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}
}  // namespace
uint32_t SelfTestCount() {
  fprintf(stderr, "paths: npu-ew=%u row-lut=%u col-lut=%u step=%u plain=%u\n",
          g_path_npu, g_path_row, g_path_col, g_path_step, g_path_plain);
  return g_checked;
}
#endif

bool AddInt8(const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int8_t* out) {
  if (!AddInt8Impl(p, s1, d1, s2, d2, so, out)) return false;
#if FAST_OPS_SELFTEST
  SetCompareShape(so);
  tflite::reference_integer_ops::BroadcastAdd4DSlow(p, s1, d1, s2, d2, so, g_ref);
  Compare("ADD", out, g_ref, so.FlatSize());
  Fill(g_rnd1, s1.FlatSize());
  Fill(g_rnd2, s2.FlatSize());
  if (AddInt8Impl(p, s1, g_rnd1, s2, g_rnd2, so, g_fast)) {
    tflite::reference_integer_ops::BroadcastAdd4DSlow(p, s1, g_rnd1, s2, g_rnd2, so, g_ref);
    Compare("ADD(fuzz)", g_fast, g_ref, so.FlatSize());
  }
#endif
  return true;
}

bool SubInt8(const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int8_t* out) {
  if (!SubInt8Impl(p, s1, d1, s2, d2, so, out)) return false;
#if FAST_OPS_SELFTEST
  SetCompareShape(so);
  tflite::reference_ops::BroadcastQuantSubSlow(p, s1, d1, s2, d2, so, g_ref);
  Compare("SUB", out, g_ref, so.FlatSize());
  Fill(g_rnd1, s1.FlatSize());
  Fill(g_rnd2, s2.FlatSize());
  if (SubInt8Impl(p, s1, g_rnd1, s2, g_rnd2, so, g_fast)) {
    tflite::reference_ops::BroadcastQuantSubSlow(p, s1, g_rnd1, s2, g_rnd2, so, g_ref);
    Compare("SUB(fuzz)", g_fast, g_ref, so.FlatSize());
  }
#endif
  return true;
}

bool SquaredDifferenceInt8(const ArithmeticParams& p, const RuntimeShape& s1,
                           const int8_t* d1, const RuntimeShape& s2,
                           const int8_t* d2, const RuntimeShape& so,
                           int8_t* out) {
  if (!SquaredDifferenceInt8Impl(p, s1, d1, s2, d2, so, out)) return false;
#if FAST_OPS_SELFTEST
  SetCompareShape(so);
  tflite::reference_integer_ops::BroadcastBinaryFunction4DSlow(
      p, s1, d1, s2, d2, so, g_ref, tflite::reference_integer_ops::CheckArithmeticParams,
      SquaredDifferenceRef);
  Compare("SQUARED_DIFFERENCE", out, g_ref, so.FlatSize());
  Fill(g_rnd1, s1.FlatSize());
  Fill(g_rnd2, s2.FlatSize());
  if (SquaredDifferenceInt8Impl(p, s1, g_rnd1, s2, g_rnd2, so, g_fast)) {
    tflite::reference_integer_ops::BroadcastBinaryFunction4DSlow(p, s1, g_rnd1, s2, g_rnd2, so, g_ref, tflite::reference_integer_ops::CheckArithmeticParams, SquaredDifferenceRef);
    Compare("SQUARED_DIFFERENCE(fuzz)", g_fast, g_ref, so.FlatSize());
  }
#endif
  return true;
}

bool MulInt8(const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int8_t* out) {
  if (!MulInt8Impl(p, s1, d1, s2, d2, so, out)) return false;
#if FAST_OPS_SELFTEST
  SetCompareShape(so);
  tflite::reference_integer_ops::BroadcastMul4DSlow(p, s1, d1, s2, d2, so, g_ref);
  Compare("MUL", out, g_ref, so.FlatSize());
  Fill(g_rnd1, s1.FlatSize());
  Fill(g_rnd2, s2.FlatSize());
  if (MulInt8Impl(p, s1, g_rnd1, s2, g_rnd2, so, g_fast)) {
    tflite::reference_integer_ops::BroadcastMul4DSlow(p, s1, g_rnd1, s2, g_rnd2, so, g_ref);
    Compare("MUL(fuzz)", g_fast, g_ref, so.FlatSize());
  }
#endif
  return true;
}

bool MeanInt8(const int8_t* in, const int* in_dims, int in_ndims,
              const int* axis, int num_axis, int8_t* out, bool quantized,
              int32_t in_zp, float in_scale, int32_t out_zp, float out_scale) {
  if (!MeanInt8Impl(in, in_dims, in_ndims, axis, num_axis, out, quantized,
                    in_zp, in_scale, out_zp, out_scale)) {
    return false;
  }
#if FAST_OPS_SELFTEST
  int rows = 1;
  for (int i = 0; i < in_ndims - 1; ++i) rows *= in_dims[i];
  int out_dims[8];
  for (int i = 0; i < in_ndims; ++i) out_dims[i] = in_dims[i];
  out_dims[in_ndims - 1] = 1;
  {
    int32_t od[8];
    for (int i = 0; i < in_ndims; ++i) od[i] = out_dims[i];
    SetCompareShape(RuntimeShape(in_ndims, od));
  }
  static int32_t temp_sum[1 << 16];
  int temp_index[8], resolved_axis[8];
  if (quantized) {
    tflite::reference_ops::QuantizedMeanOrSum<int8_t, int32_t>(
        in, in_zp, in_scale, in_dims, in_ndims, g_ref, out_zp, out_scale,
        out_dims, in_ndims, axis, num_axis, true, temp_index, resolved_axis,
        temp_sum, false);
  } else {
    tflite::reference_ops::Mean<int8_t, int32_t>(
        in, in_dims, in_ndims, g_ref, out_dims, in_ndims, axis, num_axis, true,
        temp_index, resolved_axis, temp_sum);
  }
  Compare(quantized ? "MEAN(q)" : "MEAN", out, g_ref, rows);
  int n_in = rows * in_dims[in_ndims - 1];
  Fill(g_rnd1, n_in);
  MeanInt8Impl(g_rnd1, in_dims, in_ndims, axis, num_axis, g_fast, quantized,
               in_zp, in_scale, out_zp, out_scale);
  if (quantized) {
    tflite::reference_ops::QuantizedMeanOrSum<int8_t, int32_t>(
        g_rnd1, in_zp, in_scale, in_dims, in_ndims, g_ref, out_zp, out_scale,
        out_dims, in_ndims, axis, num_axis, true, temp_index, resolved_axis,
        temp_sum, false);
  } else {
    tflite::reference_ops::Mean<int8_t, int32_t>(
        g_rnd1, in_dims, in_ndims, g_ref, out_dims, in_ndims, axis, num_axis,
        true, temp_index, resolved_axis, temp_sum);
  }
  Compare("MEAN(fuzz)", g_fast, g_ref, rows);
#endif
  return true;
}

bool SoftmaxInt8(const tflite::SoftmaxParams& p, const RuntimeShape& in_shape,
                 const int8_t* in, const RuntimeShape& out_shape, int8_t* out) {
  if (!SoftmaxInt8Impl(p, in_shape, in, out_shape, out)) return false;
#if FAST_OPS_SELFTEST
  SetCompareShape(out_shape);
  tflite::reference_ops::Softmax(p, in_shape, in, out_shape, g_ref);
  Compare("SOFTMAX", out, g_ref, out_shape.FlatSize());
  Fill(g_rnd1, in_shape.FlatSize());
  SoftmaxInt8Impl(p, in_shape, g_rnd1, out_shape, g_fast);
  tflite::reference_ops::Softmax(p, in_shape, g_rnd1, out_shape, g_ref);
  Compare("SOFTMAX(fuzz)", g_fast, g_ref, out_shape.FlatSize());
#endif
  return true;
}

// ---------------------------------------------------------------------------
void CopyBytes(void* dst, const void* src, uint32_t n) {
#if !defined(NPU_CP_DISABLE)
  // Large aligned copies (RESHAPE: 64 KB) on the NPU strided copy engine
  // (npu_cp.h): streams at close to 4 bytes/cycle, no CPU cache traffic.
  if (n >= 4096 && npu_cp_copy(dst, src, n)) return;
#endif
  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* s = static_cast<const uint8_t*>(src);
  if (((reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(s)) & 3) == 0) {
    uint32_t* dw = reinterpret_cast<uint32_t*>(d);
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(s);
    uint32_t nw = n >> 2;
    while (nw >= 8) {
      const uint32_t w0 = sw[0], w1 = sw[1], w2 = sw[2], w3 = sw[3];
      const uint32_t w4 = sw[4], w5 = sw[5], w6 = sw[6], w7 = sw[7];
      dw[0] = w0; dw[1] = w1; dw[2] = w2; dw[3] = w3;
      dw[4] = w4; dw[5] = w5; dw[6] = w6; dw[7] = w7;
      dw += 8;
      sw += 8;
      nw -= 8;
    }
    while (nw--) *dw++ = *sw++;
    d = reinterpret_cast<uint8_t*>(dw);
    s = reinterpret_cast<const uint8_t*>(sw);
    n &= 3;
  }
  while (n--) *d++ = *s++;
}

#if !defined(NPU_CP_DISABLE)
// TRANSPOSE on the NPU copy engine. Output axis k has extent ext[k] and input
// stride st[k]; the innermost axis is a contiguous run on both sides. The
// outer axis with the most entries becomes the engine's row axis (one RUN
// copies ext[ra] runs), the remaining outer axes are looped here. BERT's
// head split [125,8,64] -> [8,125,64]: 8 RUNs of 125 rows of 64 bytes.
static bool TransposeNpu(const int* ext, const int* st, int nd, const int8_t* in,
                         int8_t* out) {
  const uint32_t run = static_cast<uint32_t>(ext[nd - 1]);
  uint32_t total = run;
  for (int k = 0; k < nd - 1; ++k) total *= static_cast<uint32_t>(ext[k]);
  if (nd < 2 || total < 4096 || (run & 3)) return false;
  const uintptr_t ia = reinterpret_cast<uintptr_t>(in), oa = reinterpret_cast<uintptr_t>(out);
  if (!(ia + total <= oa || oa + total <= ia)) return false;
  int ost[6];
  ost[nd - 1] = 1;
  for (int k = nd - 2; k >= 0; --k) ost[k] = ost[k + 1] * ext[k + 1];
  int ra = -1;
  for (int k = 0; k < nd - 1; ++k)
    if (ext[k] > 1 && (ra < 0 || ext[k] > ext[ra])) ra = k;
  const uint32_t rows = ra < 0 ? 1u : static_cast<uint32_t>(ext[ra]);
  const uint32_t sp = ra < 0 ? run : static_cast<uint32_t>(st[ra]);
  const uint32_t dp = ra < 0 ? run : static_cast<uint32_t>(ost[ra]);
  const uint32_t nruns = total / (run * rows);
  if (nruns > 256 || !npu_cp_ok(out, in, run, rows, sp, dp)) return false;
  npu_cp_cache(in, total, out, total);
  int idx[6] = {0, 0, 0, 0, 0, 0};
  uint32_t so = 0, d_o = 0;
  for (uint32_t r = 0; r < nruns; ++r) {
    npu_cp_run(out + d_o, in + so, run, rows, sp, dp);
    for (int k = nd - 2; k >= 0; --k) {  // odometer over the other outer axes
      if (k == ra) continue;
      so += st[k];
      d_o += ost[k];
      if (++idx[k] < ext[k]) break;
      so -= st[k] * ext[k];
      d_o -= ost[k] * ext[k];
      idx[k] = 0;
    }
  }
  g_npu_cp_stats.kbytes += total >> 10;
  return true;
}
#endif

static bool TransposeInt8Impl(const tflite::TransposeParams& p,
                              const RuntimeShape& in_shape, const int8_t* in,
                              const RuntimeShape& out_shape, int8_t* out) {
  const int nd = in_shape.DimensionsCount();
  if (nd < 1 || nd > 6 || p.perm_count != nd ||
      out_shape.DimensionsCount() != nd || p.perm[nd - 1] != nd - 1) {
    return false;
  }
  int in_stride[6];
  in_stride[nd - 1] = 1;
  for (int i = nd - 2; i >= 0; --i) {
    in_stride[i] = in_stride[i + 1] * in_shape.Dims(i + 1);
  }
  // Output index (o_0, ..., o_{nd-1}) reads input offset sum_k o_k *
  // in_stride[perm[k]]; the innermost axis is contiguous on both sides.
  int ext[6], st[6];
  for (int k = 0; k < nd; ++k) {
    if (p.perm[k] < 0 || p.perm[k] >= nd) return false;
    ext[k] = out_shape.Dims(k);
    if (ext[k] != in_shape.Dims(p.perm[k])) return false;
    st[k] = in_stride[p.perm[k]];
  }
#if !defined(NPU_CP_DISABLE)
  if (TransposeNpu(ext, st, nd, in, out)) return true;
#endif
  const uint32_t run = static_cast<uint32_t>(ext[nd - 1]);
  const int outer = nd - 1;
  int idx[6] = {0, 0, 0, 0, 0, 0};
  int total = 1;
  for (int k = 0; k < outer; ++k) total *= ext[k];
  int src = 0;
  for (int r = 0; r < total; ++r) {
    CopyBytes(out, in + src, run);
    out += run;
    for (int k = outer - 1; k >= 0; --k) {  // odometer, last outer axis fastest
      src += st[k];
      if (++idx[k] < ext[k]) break;
      src -= st[k] * ext[k];
      idx[k] = 0;
    }
  }
  return true;
}

bool TransposeInt8(const tflite::TransposeParams& p, const RuntimeShape& in_shape,
                   const int8_t* in, const RuntimeShape& out_shape, int8_t* out) {
  if (!TransposeInt8Impl(p, in_shape, in, out_shape, out)) return false;
#if FAST_OPS_SELFTEST
  {
    const int n = out_shape.FlatSize();
    if (n <= (int)sizeof(g_ref)) {
      tflite::reference_ops::Transpose(p, in_shape, in, out_shape, g_ref);
      g_cmp_rows = 1;
      Compare("TRANSPOSE", out, g_ref, n);
    }
  }
#endif
  return true;
}


// Identity matrix for TransposeLast2Int8 on the NPU (A operand, lda kEyeMax).
// In .bss (zeroed by crt0); built on first use, s_eye[0] == 1 marks it built.
constexpr int kEyeMax = 128;
alignas(32) static int8_t s_eye[kEyeMax * kEyeMax];

bool TransposeLast2Int8(const RuntimeShape& in_shape, const int8_t* in,
                        int8_t* out) {
  const int nd = in_shape.DimensionsCount();
  if (nd < 2 || nd > 6) return false;
  const int R = in_shape.Dims(nd - 2);
  const int C = in_shape.Dims(nd - 1);
  int batches = 1;
  for (int i = 0; i < nd - 2; ++i) batches *= in_shape.Dims(i);
  // On the NPU: C[m][n] = sum_k I[m][k] * B[n][k] = B[n][m] with B = src
  // (R rows of C bytes) is the transpose. Offsets 0, no bias, and the requant
  // multiplier 2^30 with shift 1 returns acc unchanged, so the result is the
  // same bytes as the loop below. (PV's V: 8 x [125 x 64] per call.)
  bool npu_ok = false;
#if !defined(NPU_CP_DISABLE)
  if (C <= kEyeMax && R <= 4095 && R * C >= 1024) {
    if (s_eye[0] != 1) {
      for (int i = 0; i < kEyeMax * kEyeMax; ++i) s_eye[i] = 0;
      for (int i = 0; i < kEyeMax; ++i) s_eye[i * kEyeMax + i] = 1;
    }
    npu_ok = true;
    for (int b = 0; b < batches && npu_ok; ++b)
      npu_ok = npu_gemm_int8(s_eye, kEyeMax, 0, in + b * R * C, C, 0,
                             /*b_is_const=*/false, nullptr, out + b * R * C, R,
                             C, R, C, 1 << 30, 1, 0, -128, 127);
  }
#endif
  for (int b = 0; b < batches && !npu_ok; ++b) {
    const int8_t* src = in + b * R * C;
    int8_t* dst = out + b * R * C;
    for (int r = 0; r < R; ++r) {
      const int8_t* s = src + r * C;
      int8_t* d = dst + r;
      for (int c = 0; c < C; ++c) d[c * R] = s[c];
    }
  }
#if FAST_OPS_SELFTEST
  {
    const int n = in_shape.FlatSize();
    tflite::TransposeParams p;
    p.perm_count = nd;
    for (int i = 0; i < nd; ++i) p.perm[i] = i;
    p.perm[nd - 2] = nd - 1;
    p.perm[nd - 1] = nd - 2;
    RuntimeShape os(in_shape);
    os.SetDim(nd - 2, C);
    os.SetDim(nd - 1, R);
    if (n <= (int)sizeof(g_ref)) {
      tflite::reference_ops::Transpose(p, in_shape, in, os, g_ref);
      g_cmp_rows = 1;
      Compare("TRANSPOSE_LAST2", out, g_ref, n);
    }
  }
#endif
  return true;
}

bool GatherRowsInt8(int8_t* out, const int8_t* in, const int32_t* idx, int count,
                    int inner, int axis_size) {
  if (count <= 0 || inner < 64 || (inner & 3) || axis_size <= 0) return false;
  if (((uintptr_t)in & 3u) || ((uintptr_t)out & 3u)) return false;
  const uint64_t out_bytes = (uint64_t)count * (uint64_t)inner;
  if (out_bytes < kNpuCleanWalkMin || out_bytes > NPU_CP_MAX_LEN) return false;
  for (int c = 0; c < count; ++c)
    if (idx[c] < 0 || idx[c] >= axis_size) return false;
  // the table and the output must not overlap
  const uint64_t i0 = (uintptr_t)in, i1 = i0 + (uint64_t)axis_size * (uint64_t)inner;
  const uint64_t o0 = (uintptr_t)out, o1 = o0 + out_bytes;
  if (!(i1 <= o0 || o1 <= i0)) return false;
  // One walk covers every row when the build has walk-invalidate; otherwise
  // each row gets its own clean (source) / flush (destination).
  const bool walked = npu_cache_walk_batch((uint32_t)out_bytes);
  for (int c = 0; c < count; ++c) {
    const int8_t* src = in + (size_t)idx[c] * (size_t)inner;
    int8_t* dst = out + (size_t)c * (size_t)inner;
    if (!walked) npu_cp_cache(src, (uint32_t)inner, dst, (uint32_t)inner);
    npu_cp_run(dst, src, (uint32_t)inner, 1, (uint32_t)inner, (uint32_t)inner);
  }
  return true;
}

void PrewarmAddLikeTables(int32_t in1_off, int32_t in1_mult, int in1_shift, int32_t in2_off,
                          int32_t in2_mult, int in2_shift, int left_shift) {
  // same key as AddLike's NPU path
  const int32_t key[kEwTabKey] = {1, in1_off, in1_mult, in1_shift, in2_off, in2_mult, in2_shift,
                                  left_shift};
  bool fresh = false;
  int32_t* tab = EwTabSlot(key, &fresh);
  if (tab != nullptr && fresh)
    FillAddLikeTables(tab, in1_off, in1_mult, in1_shift, in2_off, in2_mult, in2_shift,
                      left_shift);
}

void PrewarmSoftmaxTables(int32_t input_multiplier, int32_t input_left_shift,
                          int32_t diff_min) {
  SmTablesFor(input_multiplier, input_left_shift, diff_min);
}

template <AddKind K>
static void PrewarmScalarAddLikeK(const ArithmeticParams& p, int side, int8_t value) {
  const int32_t* const S1 =
      SideTable(p.input1_offset, p.left_shift, p.input1_multiplier, p.input1_shift) + 128;
  const int32_t* const S2 =
      SideTable(p.input2_offset, p.left_shift, p.input2_multiplier, p.input2_shift) + 128;
  auto direct = [&p, S1, S2](int8_t a, int8_t b) -> int8_t {  // as in AddLike
    return FinishAddLike<K>(S1[a], S2[b], p);
  };
  int32_t fkey[kScFKey];
  AddLikeScalarKey<K>(p, fkey);
  ScalarLut(fkey, side, value, direct, true);
}

void PrewarmScalarAddLike(int kind, const ArithmeticParams& p, int side, int8_t value) {
  if (kind == 0) PrewarmScalarAddLikeK<AddKind::kAdd>(p, side, value);
  if (kind == 1) PrewarmScalarAddLikeK<AddKind::kSub>(p, side, value);
  if (kind == 2) PrewarmScalarAddLikeK<AddKind::kSqDiff>(p, side, value);
}

void PrewarmScalarMul(const ArithmeticParams& p, int side, int8_t value) {
  auto f = [&p](int8_t a, int8_t b) -> int8_t { return MulOne(p, a, b); };  // as in MulInt8Impl
  int32_t fkey[kScFKey];
  MulScalarKey(p, fkey);
  ScalarLut(fkey, side, value, f, true);
}

void PrewarmMeanInt8(int depth, int32_t in_zp, float in_scale, int32_t out_zp,
                     float out_scale) {
  const float scale = in_scale / out_scale;  // as in MeanInt8Impl
  const float bias = -in_zp * scale;
  MeanThrFor(depth, scale, bias, out_zp, true);
}

bool TransposeInt8Slice0(const tflite::TransposeParams& params, const RuntimeShape& in_shape,
                         const int8_t* in, const RuntimeShape& out_shape, int8_t* out,
                         int axis) {
  const int r = out_shape.DimensionsCount();
  if (r < 1 || r > 6 || in_shape.DimensionsCount() != r || params.perm_count != r ||
      axis < 0 || axis >= r) {
    return false;
  }
  int is[6], os[6], od[6];
  is[r - 1] = 1;
  os[r - 1] = 1;
  for (int k = r - 2; k >= 0; --k) {
    is[k] = is[k + 1] * in_shape.Dims(k + 1);
    os[k] = os[k + 1] * out_shape.Dims(k + 1);
  }
  int pst[6];  // input stride of each output axis
  for (int k = 0; k < r; ++k) {
    od[k] = out_shape.Dims(k);
    const int pk = params.perm[k];
    if (pk < 0 || pk >= r || in_shape.Dims(pk) != od[k]) return false;
    pst[k] = is[pk];
  }
  od[axis] = od[axis] > 0 ? 1 : 0;  // index 0 only
  // innermost axis: a run when it is contiguous in the input
  const int inner = od[r - 1];
  const bool run = pst[r - 1] == 1;
  int idx[6] = {0, 0, 0, 0, 0, 0};
  for (int k = 0; k < r; ++k)
    if (od[k] == 0) return true;
  while (true) {
    int io = 0, oo = 0;
    for (int k = 0; k < r - 1; ++k) {
      io += idx[k] * pst[k];
      oo += idx[k] * os[k];
    }
    if (run) {
      memcpy(out + oo, in + io, inner);
    } else {
      for (int i = 0; i < inner; ++i) out[oo + i] = in[io + i * pst[r - 1]];
    }
    int k = r - 2;
    for (; k >= 0; --k) {
      if (++idx[k] < od[k]) break;
      idx[k] = 0;
    }
    if (k < 0) break;
  }
  return true;
}

}  // namespace fast_ops

#endif  // TFLM_MODEL_ENABLED
