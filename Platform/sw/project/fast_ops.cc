// See fast_ops.h. All arithmetic below is copied from, or calls, the TFLM
// reference implementation so that results are bit-identical.
// Drop gemmlowp's assert() range checks in this translation unit only (they
// sit inside the per-element fixed-point helpers). Results are unchanged.
#ifndef NDEBUG
#define NDEBUG 1
#endif
#include "fast_ops.h"

#include "cls_skip.h"
#include "npu_cp.h"
#include "npu_ew.h"
#include "npu_sm.h"
#if NPU_OP_PROFILE
#include "perf.h"
uint64_t g_softmax_prof[3];  // table build, max+sum, output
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

constexpr int kScalarLutCacheSize = 32;

struct ScalarLutKey {
  uint8_t kind;   // 0=Add, 1=Sub, 2=SqDiff, 3=Mul
  uint8_t side;   // 0: input2 is scalar, 1: input1 is scalar
  int8_t scalar;
  uint8_t pad;
  int32_t left_shift;
  int32_t in1_off, in1_m, in1_s;
  int32_t in2_off, in2_m, in2_s;
  int32_t out_m, out_s, out_off;
  int32_t amin, amax;
};

struct ScalarLutCache {
  int count;
  int victim;
  int last_hit;
  int pad;
  ScalarLutKey keys[kScalarLutCacheSize];
  int8_t luts[kScalarLutCacheSize][256];
};

ScalarLutCache g_scalar_lut_cache;  // ~10 KB -> .bss

inline bool SameScalarKey(const ScalarLutKey& a, const ScalarLutKey& b) {
  return a.kind == b.kind && a.side == b.side && a.scalar == b.scalar &&
         a.left_shift == b.left_shift && a.in1_off == b.in1_off &&
         a.in1_m == b.in1_m && a.in1_s == b.in1_s && a.in2_off == b.in2_off &&
         a.in2_m == b.in2_m && a.in2_s == b.in2_s && a.out_m == b.out_m &&
         a.out_s == b.out_s && a.out_off == b.out_off && a.amin == b.amin &&
         a.amax == b.amax;
}

int FindScalarLut(const ScalarLutKey& key) {
  const int n = g_scalar_lut_cache.count;
  if (n <= 0) return -1;
  int start = g_scalar_lut_cache.last_hit + 1;
  if (start >= n) start = 0;
  for (int i = 0; i < n; ++i) {
    const int idx = (start + i < n) ? (start + i) : (start + i - n);
    if (SameScalarKey(g_scalar_lut_cache.keys[idx], key)) {
      g_scalar_lut_cache.last_hit = idx;
      return idx;
    }
  }
  return -1;
}

int AllocScalarLutSlot(const ScalarLutKey& key) {
  int slot;
  if (g_scalar_lut_cache.count < kScalarLutCacheSize) {
    slot = g_scalar_lut_cache.count++;
  } else {
    slot = g_scalar_lut_cache.victim;
    g_scalar_lut_cache.victim = (slot + 1) % kScalarLutCacheSize;
  }
  g_scalar_lut_cache.keys[slot] = key;
  g_scalar_lut_cache.last_hit = slot;
  return slot;
}

inline ScalarLutKey MakeScalarKey(uint8_t kind, uint8_t side, int8_t scalar,
                                  const ArithmeticParams& p) {
  ScalarLutKey k;
  k.kind = kind;
  k.side = side;
  k.scalar = scalar;
  k.pad = 0;
  if (kind == 3) {
    k.left_shift = 0;
    k.in1_m = k.in1_s = k.in2_m = k.in2_s = 0;
  } else {
    k.left_shift = p.left_shift;
    k.in1_m = p.input1_multiplier;
    k.in1_s = p.input1_shift;
    k.in2_m = p.input2_multiplier;
    k.in2_s = p.input2_shift;
  }
  k.in1_off = p.input1_offset;
  k.in2_off = p.input2_offset;
  k.out_m = p.output_multiplier;
  k.out_s = p.output_shift;
  k.out_off = p.output_offset;
  k.amin = p.quantized_activation_min;
  k.amax = p.quantized_activation_max;
  return k;
}

template <typename FillFn>
bool TryScalarCached(uint8_t kind, const ArithmeticParams& p, const Walk& w,
                     const RuntimeShape& s1, const int8_t* d1,
                     const RuntimeShape& s2, const int8_t* d2, int flat,
                     int8_t* out, const FillFn& fill_lut) {
  int side = -1;
  int8_t sv = 0;
  if (s2.FlatSize() == 1 && s1.FlatSize() == flat) {
    side = 0;
    sv = d2[0];
  } else if (s1.FlatSize() == 1 && s2.FlatSize() == flat) {
    side = 1;
    sv = d1[0];
  } else {
    return false;
  }
  const ScalarLutKey key =
      MakeScalarKey(kind, static_cast<uint8_t>(side), sv, p);
  int slot = FindScalarLut(key);
  if (slot < 0) {
    slot = AllocScalarLutSlot(key);
    fill_lut(side, sv, g_scalar_lut_cache.luts[slot]);
  }
  const int8_t* L = g_scalar_lut_cache.luts[slot] + 128;
  const bool full = (w.rows2 == w.ext[2]);
  if (side == 0) {
    if (full) {
      Map1(d1, out, flat, [L](int, int8_t x) -> int8_t { return L[x]; });
    } else {
      RunWalk(w, d1, d2, out, [L](int8_t a, int8_t) -> int8_t { return L[a]; });
    }
  } else {
    if (full) {
      Map1(d2, out, flat, [L](int, int8_t x) -> int8_t { return L[x]; });
    } else {
      RunWalk(w, d1, d2, out, [L](int8_t, int8_t b) -> int8_t { return L[b]; });
    }
  }
  return true;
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

template <AddKind K>
bool AddLike(const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int8_t* out) {
  Walk w;
  if (!MakeWalk(s1, s2, so, &w)) return false;
  const int flat = FlatOf(w);

  auto direct = [&p](int8_t a, int8_t b) -> int8_t {
    return FinishAddLike<K>(
        ScaledInput(a, p.input1_offset, p.left_shift, p.input1_multiplier,
                    p.input1_shift),
        ScaledInput(b, p.input2_offset, p.left_shift, p.input2_multiplier,
                    p.input2_shift),
        p);
  };
  {
    EwPlan ep;
    Requant chk;
    if (PlanNpuEw(w, d1, d2, &ep) &&
        Requant::FromSmallerThanOne(p.output_multiplier, p.output_shift, &chk)) {
      int32_t tab[512];
      for (int v = -128; v < 128; ++v) {
        tab[v + 128] = ScaledInput((int8_t)v, p.input1_offset, p.left_shift,
                                   p.input1_multiplier, p.input1_shift);
        tab[256 + v + 128] = ScaledInput((int8_t)v, p.input2_offset, p.left_shift,
                                         p.input2_multiplier, p.input2_shift);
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
  const uint8_t kind_id = K == AddKind::kAdd ? 0u : K == AddKind::kSub ? 1u : 2u;
  if (TryScalarCached(kind_id, p, w, s1, d1, s2, d2, flat, out,
                      [&p](int side, int8_t sv, int8_t* lut) {
                        Requant rq;
                        const bool fast_rq = Requant::FromSmallerThanOne(
                            p.output_multiplier, p.output_shift, &rq);
                        if (side == 0) {
                          const int32_t sb = ScaledInput(
                              sv, p.input2_offset, p.left_shift,
                              p.input2_multiplier, p.input2_shift);
                          for (int v = -128; v < 128; ++v) {
                            const int32_t sa = ScaledInput(
                                static_cast<int8_t>(v), p.input1_offset,
                                p.left_shift, p.input1_multiplier,
                                p.input1_shift);
                            lut[v + 128] =
                                fast_rq ? FinishAddLikeFast<K>(sa, sb, rq, p)
                                        : FinishAddLike<K>(sa, sb, p);
                          }
                        } else {
                          const int32_t sa = ScaledInput(
                              sv, p.input1_offset, p.left_shift,
                              p.input1_multiplier, p.input1_shift);
                          for (int v = -128; v < 128; ++v) {
                            const int32_t sb = ScaledInput(
                                static_cast<int8_t>(v), p.input2_offset,
                                p.left_shift, p.input2_multiplier,
                                p.input2_shift);
                            lut[v + 128] =
                                fast_rq ? FinishAddLikeFast<K>(sa, sb, rq, p)
                                        : FinishAddLike<K>(sa, sb, p);
                          }
                        }
                      })) {
    return true;
  }

  if (flat < kTableMinElems) {
    RunWalk(w, d1, d2, out, direct);
    return true;
  }
  int32_t t1[256], t2[256];
  for (int v = -128; v < 128; ++v) {
    t1[v + 128] = ScaledInput((int8_t)v, p.input1_offset, p.left_shift,
                              p.input1_multiplier, p.input1_shift);
    t2[v + 128] = ScaledInput((int8_t)v, p.input2_offset, p.left_shift,
                              p.input2_multiplier, p.input2_shift);
  }
  const int32_t* T1 = t1 + 128;
  const int32_t* T2 = t2 + 128;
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

constexpr int kMeanLutCacheSize = 48;

struct MeanLutEntry {
  int depth;
  int32_t in_zp;
  int32_t out_zp;
  float in_scale;
  float out_scale;
  int32_t thr[255];  // thr[k] = smallest row sum with eval_mean(sum) >= k - 127
};

struct MeanLutCache {
  int count;
  int last_hit;
  int pad[2];
  MeanLutEntry entries[kMeanLutCacheSize];
};

MeanLutCache g_mean_lut_cache;  // ~50 KB -> .bss

inline int FindMeanLut(int depth, int32_t in_zp, float in_scale,
                       int32_t out_zp, float out_scale) {
  const int n = g_mean_lut_cache.count;
  if (n <= 0) return -1;
  int start = g_mean_lut_cache.last_hit + 1;
  if (start >= n) start = 0;
  for (int i = 0; i < n; ++i) {
    const int idx = (start + i < n) ? (start + i) : (start + i - n);
    const MeanLutEntry& e = g_mean_lut_cache.entries[idx];
    if (e.depth == depth && e.in_zp == in_zp && e.out_zp == out_zp &&
        e.in_scale == in_scale && e.out_scale == out_scale) {
      g_mean_lut_cache.last_hit = idx;
      return idx;
    }
  }
  return -1;
}

inline int8_t SearchMeanLut(const int32_t* thr, int32_t sum) {
  uint32_t res = 0;
  if (sum >= thr[127]) res |= 128u;
  if (sum >= thr[(res | 64u) - 1]) res |= 64u;
  if (sum >= thr[(res | 32u) - 1]) res |= 32u;
  if (sum >= thr[(res | 16u) - 1]) res |= 16u;
  if (sum >= thr[(res | 8u) - 1]) res |= 8u;
  if (sum >= thr[(res | 4u) - 1]) res |= 4u;
  if (sum >= thr[(res | 2u) - 1]) res |= 2u;
  if (sum >= thr[(res | 1u) - 1]) res |= 1u;
  return static_cast<int8_t>(static_cast<int32_t>(res) - 128);
}

void PrecomputeMeanLut(int depth, int32_t in_zp, float in_scale,
                       int32_t out_zp, float out_scale) {
  if (depth <= 0 || depth > (1 << 23) || in_scale <= 0.0f || out_scale <= 0.0f) {
    return;
  }
  if (FindMeanLut(depth, in_zp, in_scale, out_zp, out_scale) >= 0) return;
  if (g_mean_lut_cache.count >= kMeanLutCacheSize) return;

  MeanLutEntry& e = g_mean_lut_cache.entries[g_mean_lut_cache.count];
  e.depth = depth;
  e.in_zp = in_zp;
  e.out_zp = out_zp;
  e.in_scale = in_scale;
  e.out_scale = out_scale;

  const float scale = in_scale / out_scale;
  const float bias = -in_zp * scale;
  auto eval_mean = [=](int32_t sum) -> int32_t {
    float float_mean = static_cast<float>(sum) / static_cast<float>(depth);
    float result = tflite::TfLiteMin(
        tflite::TfLiteRound(float_mean * scale + bias) + out_zp,
        static_cast<float>(std::numeric_limits<int8_t>::max()));
    result = tflite::TfLiteMax(
        result, static_cast<float>(std::numeric_limits<int8_t>::min()));
    return static_cast<int32_t>(result);
  };

  const int32_t smin = -128 * depth;
  const int32_t smax = 127 * depth;
  const int32_t max_val = eval_mean(smax);
  int32_t prev_lo = smin;
  for (int k = 0; k < 255; ++k) {
    const int32_t target = k - 127;
    if (max_val < target) {
      e.thr[k] = std::numeric_limits<int32_t>::max();
      continue;
    }
    int32_t lo = prev_lo;
    int32_t hi = smax;
    const float f_est = ((static_cast<float>(target - out_zp) - bias) / scale) *
                        static_cast<float>(depth);
    if (f_est > static_cast<float>(lo) && f_est < static_cast<float>(hi)) {
      const int32_t g = static_cast<int32_t>(f_est);
      const int32_t wlo = g - 4 > lo ? g - 4 : lo;
      const int32_t whi = g + 4 < hi ? g + 4 : hi;
      if (eval_mean(whi) >= target) hi = whi;
      if (wlo > lo && eval_mean(wlo) < target) lo = wlo + 1;
    }
    while (lo < hi) {
      const int32_t mid = lo + ((hi - lo) >> 1);
      if (eval_mean(mid) >= target) hi = mid;
      else lo = mid + 1;
    }
    e.thr[k] = lo;
    prev_lo = lo;
  }
  ++g_mean_lut_cache.count;
}

static bool MulInt8Impl(const ArithmeticParams& p, const RuntimeShape& s1,
             const int8_t* d1, const RuntimeShape& s2, const int8_t* d2,
             const RuntimeShape& so, int8_t* out) {
  Walk w;
  if (!MakeWalk(s1, s2, so, &w)) return false;
  const int flat = FlatOf(w);
  auto f = [&p](int8_t a, int8_t b) -> int8_t {
    const int32_t v1 = p.input1_offset + a;
    const int32_t v2 = p.input2_offset + b;
    const int32_t r =
        p.output_offset +
        MultiplyByQuantizedMultiplier(v1 * v2, p.output_multiplier,
                                      p.output_shift);
    return static_cast<int8_t>(
        Clamp(r, p.quantized_activation_min, p.quantized_activation_max));
  };
  {
    EwPlan ep;
    Requant chk;
    if (PlanNpuEw(w, d1, d2, &ep) &&
        Requant::FromShift(p.output_multiplier, p.output_shift, &chk)) {
      int32_t tab[512];
      for (int v = -128; v < 128; ++v) {
        tab[v + 128] = p.input1_offset + v;
        tab[256 + v + 128] = p.input2_offset + v;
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
  if (TryScalarCached(
          3u, p, w, s1, d1, s2, d2, flat, out,
          [&p, &f](int side, int8_t sv, int8_t* lut) {
            Requant rq;
            if (Requant::FromShift(p.output_multiplier, p.output_shift, &rq)) {
              const int32_t s =
                  (side == 0 ? p.input2_offset : p.input1_offset) + sv;
              const int32_t vo = (side == 0 ? p.input1_offset : p.input2_offset);
              for (int v = -128; v < 128; ++v) {
                const int32_t r = p.output_offset + rq.Apply((vo + v) * s);
                lut[v + 128] = static_cast<int8_t>(
                    Clamp(r, p.quantized_activation_min,
                          p.quantized_activation_max));
              }
            } else if (side == 0) {
              for (int v = -128; v < 128; ++v)
                lut[v + 128] = f(static_cast<int8_t>(v), sv);
            } else {
              for (int v = -128; v < 128; ++v)
                lut[v + 128] = f(sv, static_cast<int8_t>(v));
            }
          })) {
    return true;
  }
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
  const int32_t* mean_thr = nullptr;
  if (quantized) {
    const int idx = FindMeanLut(depth, in_zp, in_scale, out_zp, out_scale);
    if (idx >= 0) mean_thr = g_mean_lut_cache.entries[idx].thr;
  }
  const float scale = (quantized && !mean_thr) ? (in_scale / out_scale) : 0.0f;
  const float bias = (quantized && !mean_thr) ? (-in_zp * scale) : 0.0f;
  // [CLS] skipping: only index 0 of the second-to-last axis is consumed.
  const int row_period =
      (cls_skip::Row0Only() && in_ndims >= 2) ? in_dims[in_ndims - 2] : 1;
  auto finish = [&](int r, int32_t sum) {
    if (!quantized) {
      out[r] = static_cast<int8_t>(sum / static_cast<int32_t>(depth));
    } else if (mean_thr != nullptr) {
      out[r] = SearchMeanLut(mean_thr, sum);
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
      ok = npu_cp_rowsum(in + static_cast<size_t>(k0) * step * depth, depth, n,
                         static_cast<uint32_t>(step * depth), s_mean_sums);
      if (ok)
        for (int k = 0; k < n; ++k) finish((k0 + k) * step, s_mean_sums[k]);
    }
    if (ok) return true;   // a refused chunk: the CPU loop below redoes every row
  }
#endif
  for (int r = 0; r < rows; ++r) {
    if (row_period > 1 && r % row_period != 0) continue;
    finish(r, RowSum(in + r * depth, depth));
  }
  return true;
}

// ---------------------------------------------------------------------------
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

  // exp_raw[d] / acc[d] for input_diff = -d (d = max_in_row - x, 0..255).
  // Entries with input_diff < diff_min are 0: they add nothing to the sum and
  // give unsat_output = 0, i.e. an output of -128, exactly like the
  // reference's "else" branch.
  uint64_t sm_t0 = SM_T();
  int32_t exp_raw[256];
  int32_t acc[256];
  for (int d = 0; d < 256; ++d) {
    const int32_t input_diff = -d;
    if (input_diff >= params.diff_min) {
      const int32_t rescaled = tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
          input_diff, params.input_multiplier, params.input_left_shift);
      const FixedPoint0 e = gemmlowp::exp_on_negative_values(
          FixedPointScaledDiff::FromRaw(rescaled));
      exp_raw[d] = e.raw();
      acc[d] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
    } else {
      exp_raw[d] = 0;
      acc[d] = 0;
    }
  }

  uint64_t sm_t1 = SM_T(), sm_rows = 0, sm_out = 0;
  // [CLS] skipping: only index 0 of the second-to-last axis is consumed.
  const int row_period = (cls_skip::Row0Only() && trailing_dim >= 1)
                             ? in_shape.Dims(trailing_dim - 1)
                             : 1;
#if !defined(NPU_SM_DISABLE)
  // NPU softmax row engine: max / sum and the output stage in hardware, the
  // reciprocal (GetReciprocal) on the CPU, per row.
  if (depth >= 1 && depth <= NPU_SM_MAX_D && outer_size > 0) {
    npu_sm_begin(acc, exp_raw, in, outer_size * depth, out, outer_size * depth);
    for (int i = 0; i < outer_size; ++i) {
      if (row_period > 1 && i % row_period != 0) continue;
      const int8_t* x = in + i * depth;
      int8_t* y = out + i * depth;
      const int32_t sum_raw = static_cast<int32_t>(npu_sm_stats(x, depth));
      int num_bits_over_unit;
      const int32_t sc = tflite::GetReciprocal(sum_raw, kAccumulationIntegerBits,
                                               &num_bits_over_unit);
      const int out_shift = num_bits_over_unit + 31 - 8;
      if (sc >= 0 && out_shift >= 0 && out_shift <= 31) {
        npu_sm_out(y, sc, out_shift);
        continue;
      }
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

  for (int i = 0; i < outer_size; ++i) {
    if (row_period > 1 && i % row_period != 0) continue;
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


namespace {

// Copy n bytes from a 4-byte-aligned word buffer to an arbitrarily aligned
// destination using only 4-byte-aligned word loads/stores.
inline void CopyAlignedSrcToAnyDst(int8_t* dst, const uint32_t* src_words,
                                   int n) {
  const int8_t* src_bytes = reinterpret_cast<const int8_t*>(src_words);
  if (n < 4) {
    for (int i = 0; i < n; ++i) dst[i] = src_bytes[i];
    return;
  }
  const int mis = static_cast<int>(reinterpret_cast<uintptr_t>(dst) & 3u);
  if (mis == 0) {
    u32a* dw = reinterpret_cast<u32a*>(dst);
    const int nw = n >> 2;
    for (int i = 0; i < nw; ++i) dw[i] = src_words[i];
    for (int i = nw << 2; i < n; ++i) dst[i] = src_bytes[i];
    return;
  }
  const int head = 4 - mis;
  for (int i = 0; i < head; ++i) dst[i] = src_bytes[i];
  u32a* dw = reinterpret_cast<u32a*>(dst + head);
  const int rem = n - head;
  const int nw = rem >> 2;
  const int sh_r = head << 3;
  const int sh_l = 32 - sh_r;
  uint32_t prev = src_words[0];
  for (int i = 0; i < nw; ++i) {
    const uint32_t next = src_words[i + 1];
    dw[i] = (prev >> sh_r) | (next << sh_l);
    prev = next;
  }
  for (int pos = head + (nw << 2); pos < n; ++pos) dst[pos] = src_bytes[pos];
}

inline int BatchExtent5D(const RuntimeShape& s, int d) {
  if (s.Dims(d) == 1) return 0;
  int prod = 1;
  for (int i = d + 1; i < 5; ++i) prod *= s.Dims(i);
  return prod;
}

bool BatchMatMulRow0Int8Impl(const tflite::FullyConnectedParams& params,
                             const RuntimeShape& lhs_shape,
                             const int8_t* lhs_data,
                             const RuntimeShape& rhs_shape,
                             const int8_t* rhs_data,
                             const RuntimeShape& output_shape,
                             int8_t* output_data) {
  if (lhs_shape.DimensionsCount() < 2 || lhs_shape.DimensionsCount() > 5 ||
      rhs_shape.DimensionsCount() < 2 || rhs_shape.DimensionsCount() > 5) {
    return false;
  }
  const RuntimeShape ext_lhs = RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape ext_rhs = RuntimeShape::ExtendedShape(5, rhs_shape);
  const int M = ext_lhs.Dims(3);
  const int K = ext_lhs.Dims(4);
  const int N = ext_rhs.Dims(4);
  constexpr int kMaxN = 256;
  if (ext_rhs.Dims(3) != K || M <= 0 || K <= 0 || N <= 0 || N > kMaxN) {
    return false;
  }
  const int b0_dim = std::max(ext_lhs.Dims(0), ext_rhs.Dims(0));
  const int b1_dim = std::max(ext_lhs.Dims(1), ext_rhs.Dims(1));
  const int b2_dim = std::max(ext_lhs.Dims(2), ext_rhs.Dims(2));
  if (output_shape.FlatSize() != b0_dim * b1_dim * b2_dim * M * N) {
    return false;
  }

  const int lhs_ext0 = BatchExtent5D(ext_lhs, 0);
  const int lhs_ext1 = BatchExtent5D(ext_lhs, 1);
  const int lhs_ext2 = BatchExtent5D(ext_lhs, 2);
  const int rhs_ext0 = BatchExtent5D(ext_rhs, 0);
  const int rhs_ext1 = BatchExtent5D(ext_rhs, 1);
  const int rhs_ext2 = BatchExtent5D(ext_rhs, 2);

  const int32_t in_off = params.input_offset;
  const int32_t w_off = params.weights_offset;
  const int32_t out_off = params.output_offset;
  const int32_t out_m = params.output_multiplier;
  const int out_s = params.output_shift;
  const int32_t out_min = params.quantized_activation_min;
  const int32_t out_max = params.quantized_activation_max;

  Requant rq;
  const bool fast_rq = Requant::FromShift(out_m, out_s, &rq);
  auto finish = [&](int32_t total) -> int8_t {
    const int32_t scaled =
        out_off + (fast_rq ? rq.Apply(total)
                           : MultiplyByQuantizedMultiplier(total, out_m, out_s));
    return static_cast<int8_t>(Clamp(scaled, out_min, out_max));
  };

  for (int b0 = 0; b0 < b0_dim; ++b0) {
    const int8_t* lp0 = lhs_data + b0 * lhs_ext0;
    const int8_t* rp0 = rhs_data + b0 * rhs_ext0;
    for (int b1 = 0; b1 < b1_dim; ++b1) {
      const int8_t* lp1 = lp0 + b1 * lhs_ext1;
      const int8_t* rp1 = rp0 + b1 * rhs_ext1;
      for (int b2 = 0; b2 < b2_dim; ++b2) {
        const int8_t* p = lp1 + b2 * lhs_ext2;  // row 0 of LHS: K elements
        const int8_t* v = rp1 + b2 * rhs_ext2;  // RHS: K x N row-major
        int8_t* out = output_data +
                      ((b0 * b1_dim * b2_dim) + b1 * b2_dim + b2) * M * N;

        // Inspect P[0, 0..K-1] for zeros and constant non-zero weights.
        int32_t common_p = 0;
        int32_t sum_p = 0;
        int nz_count = 0;
        bool single_p = true;
        for (int k = 0; k < K; ++k) {
          const int32_t pk = static_cast<int32_t>(p[k]) + in_off;
          if (pk == 0) continue;
          sum_p += pk;
          if (nz_count == 0) {
            common_p = pk;
          } else if (pk != common_p) {
            single_p = false;
          }
          ++nz_count;
        }

        if (nz_count == 0) {
          const int8_t z = finish(0);
          for (int i = 0; i < N; ++i) out[i] = z;
          continue;
        }

        const bool v_aligned =
            ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(v) & 3u) == 0);
        if (single_p && nz_count <= 255 && v_aligned) {
          // Fast path: all non-zero P weights equal common_p. Accumulate
          // unsigned V^0x80 four columns per 32-bit word (16-bit SWAR lanes;
          // 255 * 255 = 65025 <= 65535, no lane carry).
          const int nw = N >> 2;
          uint32_t even[kMaxN / 4];
          uint32_t odd[kMaxN / 4];
          for (int j = 0; j < nw; ++j) {
            even[j] = 0;
            odd[j] = 0;
          }
          const int32_t zero_p = -in_off;
          for (int k = 0; k < K; ++k) {
            if (static_cast<int32_t>(p[k]) == zero_p) continue;
            const u32a* vw = reinterpret_cast<const u32a*>(v + k * N);
            for (int j = 0; j < nw; ++j) {
              const uint32_t u = vw[j] ^ 0x80808080u;
              even[j] += u & 0x00ff00ffu;
              odd[j] += (u >> 8) & 0x00ff00ffu;
            }
          }
          const int32_t bias_u = (w_off - 128) * nz_count;
          for (int j = 0; j < nw; ++j) {
            const uint32_t e = even[j];
            const uint32_t o = odd[j];
            out[4 * j + 0] =
                finish(common_p * (static_cast<int32_t>(e & 0xffffu) + bias_u));
            out[4 * j + 1] =
                finish(common_p * (static_cast<int32_t>(o & 0xffffu) + bias_u));
            out[4 * j + 2] =
                finish(common_p * (static_cast<int32_t>(e >> 16) + bias_u));
            out[4 * j + 3] =
                finish(common_p * (static_cast<int32_t>(o >> 16) + bias_u));
          }
          continue;
        }

        // General M=1 path: arbitrary P weights, still skipping zero weights
        // and walking V contiguously without transposing.
        int32_t acc[kMaxN];
        const int32_t init = w_off * sum_p;
        for (int i = 0; i < N; ++i) acc[i] = init;
        for (int k = 0; k < K; ++k) {
          const int32_t pk = static_cast<int32_t>(p[k]) + in_off;
          if (pk == 0) continue;
          const int8_t* vr = v + k * N;
          if (v_aligned) {
            const u32a* vw = reinterpret_cast<const u32a*>(vr);
            const int nw = N >> 2;
            for (int j = 0; j < nw; ++j) {
              const uint32_t w = vw[j];
              acc[4 * j + 0] += pk * static_cast<int8_t>(w);
              acc[4 * j + 1] += pk * static_cast<int8_t>(w >> 8);
              acc[4 * j + 2] += pk * static_cast<int8_t>(w >> 16);
              acc[4 * j + 3] += pk * static_cast<int8_t>(w >> 24);
            }
          } else {
            for (int i = 0; i < N; ++i) acc[i] += pk * vr[i];
          }
        }
        for (int i = 0; i < N; ++i) out[i] = finish(acc[i]);
      }
    }
  }
  return true;
}

}  // namespace

bool TransposeLast2Int8(const RuntimeShape& in_shape, const int8_t* in,
                        int8_t* out) {
  const int nd = in_shape.DimensionsCount();
  if (nd < 2 || nd > 6) return false;
  const int R = in_shape.Dims(nd - 2);
  const int C = in_shape.Dims(nd - 1);
  int batches = 1;
  for (int i = 0; i < nd - 2; ++i) batches *= in_shape.Dims(i);

  constexpr int kTileR = 64;
  constexpr uint32_t kM0 = 0x00ff00ffu;
  constexpr uint32_t kM1 = 0xff00ff00u;
  constexpr uint32_t kLo = 0x0000ffffu;
  constexpr uint32_t kHi = 0xffff0000u;

  for (int b = 0; b < batches; ++b) {
    const int8_t* src = in + b * R * C;
    int8_t* dst = out + b * R * C;
    if ((C & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 3u) == 0) {
      uint32_t buf[4][kTileR / 4];
      for (int r0 = 0; r0 < R; r0 += kTileR) {
        const int len = (R - r0 < kTileR) ? (R - r0) : kTileR;
        const int r4 = len & ~3;
        for (int c = 0; c < C; c += 4) {
          const int8_t* s = src + r0 * C + c;
          for (int k = 0; k < r4; k += 4) {
            const uint32_t w0 = *reinterpret_cast<const u32a*>(s);
            const uint32_t w1 = *reinterpret_cast<const u32a*>(s + C);
            const uint32_t w2 = *reinterpret_cast<const u32a*>(s + 2 * C);
            const uint32_t w3 = *reinterpret_cast<const u32a*>(s + 3 * C);
            s += 4 * C;
            const uint32_t a0 = (w0 & kM0) | ((w1 & kM0) << 8);
            const uint32_t a1 = ((w0 >> 8) & kM0) | (w1 & kM1);
            const uint32_t b0 = (w2 & kM0) | ((w3 & kM0) << 8);
            const uint32_t b1 = ((w2 >> 8) & kM0) | (w3 & kM1);
            const int wi = k >> 2;
            buf[0][wi] = (a0 & kLo) | (b0 << 16);
            buf[1][wi] = (a1 & kLo) | (b1 << 16);
            buf[2][wi] = (a0 >> 16) | (b0 & kHi);
            buf[3][wi] = (a1 >> 16) | (b1 & kHi);
          }
          if (r4 < len) {
            const int wi = r4 >> 2;
            buf[0][wi] = buf[1][wi] = buf[2][wi] = buf[3][wi] = 0;
            for (int k = r4; k < len; ++k) {
              const uint32_t w = *reinterpret_cast<const u32a*>(s);
              s += C;
              reinterpret_cast<int8_t*>(buf[0])[k] = static_cast<int8_t>(w);
              reinterpret_cast<int8_t*>(buf[1])[k] = static_cast<int8_t>(w >> 8);
              reinterpret_cast<int8_t*>(buf[2])[k] = static_cast<int8_t>(w >> 16);
              reinterpret_cast<int8_t*>(buf[3])[k] = static_cast<int8_t>(w >> 24);
            }
          }
          int8_t* d = dst + c * R + r0;
          CopyAlignedSrcToAnyDst(d, buf[0], len);
          CopyAlignedSrcToAnyDst(d + R, buf[1], len);
          CopyAlignedSrcToAnyDst(d + 2 * R, buf[2], len);
          CopyAlignedSrcToAnyDst(d + 3 * R, buf[3], len);
        }
      }
    } else {
      for (int r = 0; r < R; ++r) {
        const int8_t* s = src + r * C;
        int8_t* d = dst + r;
        for (int c = 0; c < C; ++c) d[c * R] = s[c];
      }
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

bool BatchMatMulRow0Int8(const tflite::FullyConnectedParams& params,
                         const RuntimeShape& lhs_shape, const int8_t* lhs_data,
                         const RuntimeShape& rhs_shape, const int8_t* rhs_data,
                         const RuntimeShape& output_shape,
                         int8_t* output_data) {
  if (!BatchMatMulRow0Int8Impl(params, lhs_shape, lhs_data, rhs_shape, rhs_data,
                               output_shape, output_data)) {
    return false;
  }
#if FAST_OPS_SELFTEST
  auto ref_row0 = [&](const int8_t* l, const int8_t* r, int8_t* o) {
    const RuntimeShape ext_lhs = RuntimeShape::ExtendedShape(5, lhs_shape);
    const RuntimeShape ext_rhs = RuntimeShape::ExtendedShape(5, rhs_shape);
    const int M = ext_lhs.Dims(3);
    const int K = ext_lhs.Dims(4);
    const int N = ext_rhs.Dims(4);
    const int b0_dim = std::max(ext_lhs.Dims(0), ext_rhs.Dims(0));
    const int b1_dim = std::max(ext_lhs.Dims(1), ext_rhs.Dims(1));
    const int b2_dim = std::max(ext_lhs.Dims(2), ext_rhs.Dims(2));
    const int lhs_ext0 = BatchExtent5D(ext_lhs, 0);
    const int lhs_ext1 = BatchExtent5D(ext_lhs, 1);
    const int lhs_ext2 = BatchExtent5D(ext_lhs, 2);
    const int rhs_ext0 = BatchExtent5D(ext_rhs, 0);
    const int rhs_ext1 = BatchExtent5D(ext_rhs, 1);
    const int rhs_ext2 = BatchExtent5D(ext_rhs, 2);
    for (int b0 = 0; b0 < b0_dim; ++b0) {
      for (int b1 = 0; b1 < b1_dim; ++b1) {
        for (int b2 = 0; b2 < b2_dim; ++b2) {
          const int8_t* p = l + b0 * lhs_ext0 + b1 * lhs_ext1 + b2 * lhs_ext2;
          const int8_t* v = r + b0 * rhs_ext0 + b1 * rhs_ext1 + b2 * rhs_ext2;
          int8_t* out = o + ((b0 * b1_dim * b2_dim) + b1 * b2_dim + b2) * M * N;
          for (int i = 0; i < N; ++i) {
            int32_t total = 0;
            for (int k = 0; k < K; ++k) {
              total += (static_cast<int32_t>(v[k * N + i]) +
                        params.weights_offset) *
                       (static_cast<int32_t>(p[k]) + params.input_offset);
            }
            int32_t s = MultiplyByQuantizedMultiplier(
                            total, params.output_multiplier,
                            params.output_shift) +
                        params.output_offset;
            out[i] = static_cast<int8_t>(
                Clamp(s, params.quantized_activation_min,
                      params.quantized_activation_max));
          }
        }
      }
    }
  };
  const int lsz = lhs_shape.FlatSize();
  const int rsz = rhs_shape.FlatSize();
  const int osz = output_shape.FlatSize();
  if (lsz <= (int)sizeof(g_rnd1) && rsz <= (int)sizeof(g_rnd2) &&
      osz <= (int)sizeof(g_ref)) {
    SetCompareShape(output_shape);
    ref_row0(lhs_data, rhs_data, g_ref);
    Compare("BMM_ROW0", output_data, g_ref, osz);
    // Fuzz general multi-valued P path
    Fill(g_rnd1, lsz);
    Fill(g_rnd2, rsz);
    BatchMatMulRow0Int8Impl(params, lhs_shape, g_rnd1, rhs_shape, g_rnd2,
                            output_shape, g_fast);
    ref_row0(g_rnd1, g_rnd2, g_ref);
    Compare("BMM_ROW0(fuzz)", g_fast, g_ref, osz);
    // Fuzz single-valued + zero P (SWAR) path
    const int8_t zp = static_cast<int8_t>(-params.input_offset);
    const int8_t cp = static_cast<int8_t>(zp == 100 ? -50 : 100);
    for (int i = 0; i < lsz; ++i) g_rnd1[i] = (g_rnd1[i] & 1) ? cp : zp;
    BatchMatMulRow0Int8Impl(params, lhs_shape, g_rnd1, rhs_shape, g_rnd2,
                            output_shape, g_fast);
    ref_row0(g_rnd1, g_rnd2, g_ref);
    Compare("BMM_ROW0(swar)", g_fast, g_ref, osz);
  }
#endif
  return true;
}

}  // namespace fast_ops
