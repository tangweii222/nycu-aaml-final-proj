// NPU GEMM driver (Final Project BERT-Medium accelerator).
//
// Computes, for 0 <= m < M, 0 <= n < N:
//   acc       = sum_k (A[m*lda + k] + a_off) * (B[n*ldb + k] + b_off) + bias[n]
//   C[m*ldc+n] = clamp(MultiplyByQuantizedMultiplier(acc, mult, shift) + out_off,
//                      act_min, act_max)
// which is exactly TFLM's per-tensor int8 FullyConnected (A = input,
// B = filter) and int8 BatchMatMul (A = rows of the output, B = columns).
//
// The engine takes operands in place at any byte alignment (see NPU.v
// header); the driver only copies B when N % TN != 0 would make the engine
// read more than 16 KiB past it, and returns false when a shape is outside
// what the hardware supports, so the caller can run the reference loop.
#ifndef PLATFORM_SW_PROJECT_NPU_GEMM_H_
#define PLATFORM_SW_PROJECT_NPU_GEMM_H_

#include <stdint.h>

// b_is_const: B is read-only model data (FC weights in .rodata) and therefore
// never dirty in the D-cache, so the cache clean walk over B can be skipped.

// Hardware geometry (must match NPU.v parameters).
#define NPU_TM 4          // rows of A processed in parallel
#define NPU_TN 13         // rows of B (output columns) processed in parallel
#define NPU_MAX_M 128     // A buffer rows
#define NPU_MAX_K 2048    // A/B buffer depth in bytes per row

// CUSTOM-0 encoding: funct3 = NPU_FUNCT3_GEMM, funct7 = register / command.
#define NPU_FUNCT3_GEMM 3
#define NPU_REG_A      0  // rs1 = A base addr,  rs2 = lda (bytes)
#define NPU_REG_B      1  // rs1 = B base addr,  rs2 = ldb (bytes)
#define NPU_REG_C      2  // rs1 = C base addr,  rs2 = ldc (bytes)
#define NPU_REG_DIM    3  // rs1 = M | (N_tiles << 16), rs2 = K | (N << 16)
#define NPU_REG_OFF    4  // rs1 = a_off[15:0] | b_off[31:16] (int16 each)
                          // rs2 = out_off[15:0] | act_min[23:16] | act_max[31:24]
#define NPU_REG_QUANT  5  // rs1 = output multiplier, rs2 = shift (signed)
#define NPU_REG_BIAS   6  // rs1 = bias addr (0 = no bias)
#define NPU_CMD_RUN    7  // run; blocks until C is in DDR; returns status

bool npu_gemm_int8(const int8_t* A, int lda, int32_t a_off,
                   const int8_t* B, int ldb, int32_t b_off, bool b_is_const,
                   const int32_t* bias, int8_t* C, int ldc,
                   int M, int N, int K, int32_t mult, int shift,
                   int32_t out_off, int32_t act_min, int32_t act_max);

// Running totals for the on-board profile print.
struct NpuGemmStats {
  uint32_t calls;
  uint32_t fallbacks;
  uint64_t macs;
  // NPU_OP_PROFILE builds only: cycles spent per phase.
  uint64_t t_copy_in, t_cache, t_run, t_copy_out;
};
extern NpuGemmStats g_npu_gemm_stats;
#if NPU_OP_PROFILE
void npu_gemm_print_shapes();  // per-shape cache / RUN cycles
void npu_gemm_microbench();    // synthetic shapes, RUN cycles
#endif

#endif  // PLATFORM_SW_PROJECT_NPU_GEMM_H_
