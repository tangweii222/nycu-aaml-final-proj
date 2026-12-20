// Bit-exact reference of the NPU GEMM datapath, shared by the host C model
// and the Verilator testbench. Requantization is written out with plain
// integer ops (as the RTL does it) and checked against TFLM's
// MultiplyByQuantizedMultiplier (gemmlowp double-rounding path) by
// `bert_host --selftest`.
#pragma once
#include <stdint.h>

static inline int32_t npu_ref_requant(int32_t acc, int32_t mult, int shift) {
  // left shift (wraps like the int32 multiply in TFLM)
  int ls = shift > 0 ? shift : 0;
  int rs = shift > 0 ? 0 : -shift;
  int32_t x = (int32_t)((uint32_t)acc << ls);
  // SaturatingRoundingDoublingHighMul(x, mult)
  int32_t srdhm;
  if (x == INT32_MIN && mult == INT32_MIN) {
    srdhm = INT32_MAX;
  } else {
    int64_t ab = (int64_t)x * (int64_t)mult;
    int64_t nudge = ab >= 0 ? (1ll << 30) : (1 - (1ll << 30));
    int64_t s = ab + nudge;
    // C division truncates toward zero
    int64_t q = s >= 0 ? (s >> 31) : -((-s) >> 31);
    srdhm = (int32_t)q;
  }
  // RoundingDivideByPOT(srdhm, rs)
  if (rs == 0) return srdhm;
  int32_t mask = (int32_t)((1ll << rs) - 1);
  int32_t rem = srdhm & mask;
  int32_t thr = (mask >> 1) + (srdhm < 0 ? 1 : 0);
  return (srdhm >> rs) + (rem > thr ? 1 : 0);
}

static inline void npu_ref_gemm(const int8_t* A, int lda, int32_t a_off,
                                const int8_t* B, int ldb, int32_t b_off,
                                const int32_t* bias, int8_t* C, int ldc, int M,
                                int N, int K, int32_t mult, int shift,
                                int32_t out_off, int32_t act_min,
                                int32_t act_max) {
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      int32_t acc = 0;
      for (int k = 0; k < K; ++k)
        acc += ((int32_t)A[m * lda + k] + a_off) * ((int32_t)B[n * ldb + k] + b_off);
      if (bias) acc += bias[n];
      int32_t v = npu_ref_requant(acc, mult, shift) + out_off;
      v = v < act_min ? act_min : v;
      v = v > act_max ? act_max : v;
      C[m * ldc + n] = (int8_t)v;
    }
  }
}
