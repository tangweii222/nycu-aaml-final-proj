// Fast int8 CPU kernels for the BERT element-wise ops (ADD, SUB, MUL,
// SQUARED_DIFFERENCE, MEAN, SOFTMAX) and data movement (TRANSPOSE, RESHAPE,
// BATCH_MATMUL's row/column transpose).
//
// Every function reproduces the TFLM reference result bit-exactly. Each output
// value is produced by the reference arithmetic (MultiplyByQuantizedMultiplier*,
// exp_on_negative_values, GetReciprocal, ...) or by an exactly equivalent
// rewrite that is proven in a comment and fuzz-checked on the host
// (host_sim, -DFAST_OPS_SELFTEST=1: every call is compared with the reference
// kernel). The speed comes from
//   * walking broadcast shapes with precomputed strides instead of the
//     per-element SubscriptToIndex of the *Slow reference paths;
//   * 256-entry tables for anything that depends on one int8 value (per-input
//     rescale, Softmax exp, whole op when the other operand is a scalar, per
//     row when it is a row scalar, per distinct value of a broadcast vector);
//   * monotone step tables for the final requantization of dense binary ops;
//   * 32-bit loads/stores (four int8 per memory instruction);
//   * computing only row 0 of the last encoder layer where that is all that
//     is consumed (cls_skip.h).
// Each returns false when the case is not covered; the caller then runs the
// reference kernel unchanged.
#ifndef PLATFORM_SW_PROJECT_FAST_OPS_H_
#define PLATFORM_SW_PROJECT_FAST_OPS_H_

#include <stdint.h>

#include "tensorflow/lite/kernels/internal/types.h"

namespace fast_ops {

// reference_integer_ops::Add / BroadcastAdd4DSlow (int8).
bool AddInt8(const tflite::ArithmeticParams& p, const tflite::RuntimeShape& s1,
             const int8_t* d1, const tflite::RuntimeShape& s2, const int8_t* d2,
             const tflite::RuntimeShape& so, int8_t* out);

// reference_ops::BroadcastQuantSubSlow<int8_t> (int8).
bool SubInt8(const tflite::ArithmeticParams& p, const tflite::RuntimeShape& s1,
             const int8_t* d1, const tflite::RuntimeShape& s2, const int8_t* d2,
             const tflite::RuntimeShape& so, int8_t* out);

// SquaredDifference (micro/kernels/squared_difference.cc, int8).
bool SquaredDifferenceInt8(const tflite::ArithmeticParams& p,
                           const tflite::RuntimeShape& s1, const int8_t* d1,
                           const tflite::RuntimeShape& s2, const int8_t* d2,
                           const tflite::RuntimeShape& so, int8_t* out);

// reference_integer_ops::Mul / BroadcastMul4DSlow (int8).
bool MulInt8(const tflite::ArithmeticParams& p, const tflite::RuntimeShape& s1,
             const int8_t* d1, const tflite::RuntimeShape& s2, const int8_t* d2,
             const tflite::RuntimeShape& so, int8_t* out);

// MEAN over the innermost axis only (int8), covering both micro reduce paths:
//   quantized == false: reference_ops::Mean<int8_t, int32_t>
//   quantized == true : reference_ops::QuantizedMeanOrSum (compute_sum=false)
bool MeanInt8(const int8_t* in, const int* in_dims, int in_ndims,
              const int* axis, int num_axis, int8_t* out, bool quantized,
              int32_t in_zp, float in_scale, int32_t out_zp, float out_scale);

// Precompute exact 255-threshold table for quantized MeanInt8 (called once
// from cls_skip::Plan() outside the timed region).
void PrecomputeMeanLut(int depth, int32_t in_zp, float in_scale,
                       int32_t out_zp, float out_scale);


// reference_ops::Softmax<int8_t, int8_t>.
bool SoftmaxInt8(const tflite::SoftmaxParams& p,
                 const tflite::RuntimeShape& in_shape, const int8_t* in,
                 const tflite::RuntimeShape& out_shape, int8_t* out);

// Pure data movement (no arithmetic):
// memcpy with 32-bit words when both pointers and n allow it.
void CopyBytes(void* dst, const void* src, uint32_t n);
// reference_ops::Transpose for 1-byte elements whose innermost axis stays
// innermost (perm[last] == last): copies contiguous runs.
bool TransposeInt8(const tflite::TransposeParams& p,
                   const tflite::RuntimeShape& in_shape, const int8_t* in,
                   const tflite::RuntimeShape& out_shape, int8_t* out);

// Swap the last two axes of a 1-byte tensor (BATCH_MATMUL's
// TransposeRowsColumns): out[b][c][r] = in[b][r][c].
bool TransposeLast2Int8(const tflite::RuntimeShape& in_shape, const int8_t* in,
                        int8_t* out);

// Row-0-only int8 BATCH_MATMUL for untransposed LHS [..., M, K] and
// untransposed RHS [..., K, N] (adj_x == false, adj_y == false).
// Computes row 0 of each batch directly along RHS's contiguous rows,
// skipping RHS transpose and NPU GEMM.
bool BatchMatMulRow0Int8(const tflite::FullyConnectedParams& params,
                         const tflite::RuntimeShape& lhs_shape,
                         const int8_t* lhs_data,
                         const tflite::RuntimeShape& rhs_shape,
                         const int8_t* rhs_data,
                         const tflite::RuntimeShape& output_shape,
                         int8_t* output_data);

#if FAST_OPS_SELFTEST
// Number of fast-op calls verified against the reference (host_sim only).
uint32_t SelfTestCount();
#endif

}  // namespace fast_ops

#endif  // PLATFORM_SW_PROJECT_FAST_OPS_H_
