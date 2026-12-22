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

// Builds the NPU element-wise tables (ScaledInput of both inputs) of an
// ADD / SUB / SQUARED_DIFFERENCE node with these parameters, as AddLike would
// on its first call. Called from the kernels' Prepare (not timed).
void PrewarmAddLikeTables(int32_t in1_off, int32_t in1_mult, int in1_shift, int32_t in2_off,
                          int32_t in2_mult, int in2_shift, int left_shift);

// Builds the softmax tables of a SOFTMAX node with these parameters, as
// SoftmaxInt8 would on its first call. Called from Prepare (not timed).
void PrewarmSoftmaxTables(int32_t input_multiplier, int32_t input_left_shift,
                          int32_t diff_min);

// Builds the output LUT of an ADD (kind 0) / SUB (1) / SQUARED_DIFFERENCE (2)
// or MUL whose operand `side` (1 or 2) is the single value `value` (a constant
// tensor), as the Eval path would. Called from Prepare (not timed).
void PrewarmScalarAddLike(int kind, const tflite::ArithmeticParams& p, int side,
                          int8_t value);
void PrewarmScalarMul(const tflite::ArithmeticParams& p, int side, int8_t value);

// Builds the finish table of a quantized int8 MEAN over an innermost axis of
// `depth` (MeanInt8 with these parameters). Called from Prepare (not timed).
void PrewarmMeanInt8(int depth, int32_t in_zp, float in_scale, int32_t out_zp,
                     float out_scale);

// TRANSPOSE writing only the output elements whose index along `axis` is 0
// (the only ones read downstream, cls_skip::Slice0Axis). The rest of the
// output is left as it was.
bool TransposeInt8Slice0(const tflite::TransposeParams& params,
                         const tflite::RuntimeShape& in_shape, const int8_t* in,
                         const tflite::RuntimeShape& out_shape, int8_t* out, int axis);

// GATHER of whole rows (embedding lookup): out row c = in row idx[c], rows
// of `inner` int8 bytes, in = [axis_size rows]. One NPU copy per row. False
// (nothing done): the shape or alignment does not suit the NPU, or it is too
// small to be worth it; the caller then runs the reference loop.
bool GatherRowsInt8(int8_t* out, const int8_t* in, const int32_t* idx, int count,
                    int inner, int axis_size);

#if FAST_OPS_SELFTEST
// Number of fast-op calls verified against the reference (host_sim only).
uint32_t SelfTestCount();
#endif

}  // namespace fast_ops

#endif  // PLATFORM_SW_PROJECT_FAST_OPS_H_
