// C functional model of the GEMM NPU (CUSTOM-0, funct3 = NPU_FUNCT3_GEMM).
// Replaces Platform/sw/app/software_cfu.cc in the host simulator. It enforces
// the same alignment / size rules as NPU.v so driver bugs show up on the host,
// and its requantization is the reference the RTL testbench compares against.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "npu_gemm.h"
#include "npu_ref.h"
#include "software_cfu.h"

namespace {
struct Regs {
  uintptr_t a, b, c, bias;
  uint32_t lda, ldb, ldc, M, N, K;
  int32_t a_off, b_off, out_off, act_min, act_max, mult, shift;
} r;
uint64_t g_runs = 0, g_macs = 0;

[[noreturn]] void die(const char* why) {
  fprintf(stderr, "NPU model: illegal RUN: %s (M=%u N=%u K=%u lda=%u ldb=%u ldc=%u)\n",
          why, r.M, r.N, r.K, r.lda, r.ldb, r.ldc);
  abort();
}

void run() {
  if ((r.a | r.b | r.c | r.bias) & 3) die("unaligned base address");
  if ((r.lda | r.ldb | r.ldc | r.K) & 3) die("lda/ldb/ldc/K not multiple of 4");
  if (r.M == 0 || r.M > NPU_MAX_M) die("M out of range");
  if (r.K == 0 || r.K > NPU_MAX_K) die("K out of range");
  if (r.N == 0 || r.N % NPU_TN) die("N not multiple of TN");
  if ((r.c | r.ldc) % NPU_TN) die("C base / ldc not TN-aligned");
  npu_ref_gemm((const int8_t*)r.a, r.lda, r.a_off, (const int8_t*)r.b, r.ldb, r.b_off,
               (const int32_t*)r.bias, (int8_t*)r.c, r.ldc, r.M, r.N, r.K, r.mult,
               r.shift, r.out_off, r.act_min, r.act_max);
  g_runs++;
  g_macs += (uint64_t)r.M * r.N * r.K;
}
}  // namespace

uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1, CfuWord rs2) {
  if (funct3 != NPU_FUNCT3_GEMM) return 0;
  switch (funct7) {
    case NPU_REG_A: r.a = rs1; r.lda = (uint32_t)rs2; break;
    case NPU_REG_B: r.b = rs1; r.ldb = (uint32_t)rs2; break;
    case NPU_REG_C: r.c = rs1; r.ldc = (uint32_t)rs2; break;
    case NPU_REG_DIM: r.M = rs1 & 0xFFFF; r.N = (rs1 >> 16) & 0xFFFF; r.K = (uint32_t)rs2; break;
    case NPU_REG_OFF:
      r.a_off = (int16_t)(rs1 & 0xFFFF); r.b_off = (int16_t)((rs1 >> 16) & 0xFFFF);
      r.out_off = (int16_t)(rs2 & 0xFFFF); r.act_min = (int8_t)((rs2 >> 16) & 0xFF);
      r.act_max = (int8_t)((rs2 >> 24) & 0xFF);
      break;
    case NPU_REG_QUANT: r.mult = (int32_t)rs1; r.shift = (int32_t)rs2; break;
    case NPU_REG_BIAS: r.bias = rs1; break;
    case NPU_CMD_RUN: run(); break;
    default: break;
  }
  return 0;
}

extern "C" void npu_model_report() {
  printf("\nNPU model: %llu GEMM runs, %.1f M MACs; driver fallbacks=%u\n",
         (unsigned long long)g_runs, g_macs / 1e6, g_npu_gemm_stats.fallbacks);
}
