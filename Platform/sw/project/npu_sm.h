// NPU softmax row engine driver (Final Project BERT-Medium accelerator).
//
// Hardware (NPU_SM in Platform/hw/srcs/NPU.v, CUSTOM-0 funct3 = 5) does the
// per-element work of TFLM's int8 Softmax for one row at a time:
//   npu_sm_stats : max of the row and sum_c acc[max - x[c]]     (returns sum)
//   npu_sm_out   : y[c] = clamp(RDBPOT(SRDHM(exp[max - x[c]], sc), shift) - 128)
// The caller computes sc / shift with TFLM's GetReciprocal on the CPU, so every
// step is TFLM's own integer arithmetic (see SoftmaxInt8Impl in fast_ops.cc).
//
// Usage: npu_sm_begin() (cache maintenance + table load), then per row
// npu_sm_stats() followed by npu_sm_out() for that same row.
#ifndef PLATFORM_SW_PROJECT_NPU_SM_H_
#define PLATFORM_SW_PROJECT_NPU_SM_H_

#include <stdint.h>

#define NPU_FUNCT3_SM 5
#define NPU_SM_MAX_D 1020   // row length limit of the engine's row buffer

// acc / exp: 256 int32 each, indexed by d = max - x (0..255).
// in / out: the op's whole input / output tensors (bytes), cleaned / flushed.
void npu_sm_begin(const int32_t* acc, const int32_t* exp, const int8_t* in,
                  int in_bytes, int8_t* out, int out_bytes);
uint32_t npu_sm_stats(const int8_t* row, int depth);
void npu_sm_out(int8_t* row_out, int32_t sc, int shift);
// After the CPU wrote an output row itself (fallback), push it to DDR before
// the engine writes neighbouring bytes.
// Per-row cache maintenance, for callers that passed 0 bytes to
// npu_sm_begin() (row subsets): call before npu_sm_stats() of that row.
void npu_sm_row_cache(const int8_t* row_in, int8_t* row_out, int depth);
void npu_sm_cpu_row_done(int8_t* row_out, int depth);

struct NpuSmStats {
  uint32_t ops;
  uint32_t rows;
  uint32_t cpu_rows;
};
extern NpuSmStats g_npu_sm_stats;

#endif  // PLATFORM_SW_PROJECT_NPU_SM_H_
