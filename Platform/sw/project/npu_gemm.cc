#include "npu_gemm.h"

#include <stddef.h>
#include <stdint.h>

#include "cfu.h"

NpuGemmStats g_npu_gemm_stats = {0, 0, 0};

namespace {

// ---------------------------------------------------------------------------
// D-cache maintenance (Zicbom). The NPU AXI master bypasses the CPU's
// write-back D-cache, so:
//   * operands written by the CPU must be cleaned (written back) first;
//   * the output region must be flushed (written back + invalidated) so the CPU
//     neither reads stale lines nor later evicts old dirty lines over C.
// The CPU stalls on the NPU instruction, so nothing re-dirties C meanwhile.
// ---------------------------------------------------------------------------
constexpr uintptr_t kLine = 32;

inline void cbo_clean_line(uintptr_t a) {
#if defined(__riscv)
  register uintptr_t a0 asm("a0") = a;
  __asm__ volatile(".word 0x0015200F" : "+r"(a0) : : "memory");  // cbo.clean (a0)
#else
  (void)a;
#endif
}
inline void cbo_flush_line(uintptr_t a) {
#if defined(__riscv)
  register uintptr_t a0 asm("a0") = a;
  __asm__ volatile(".word 0x0025200F" : "+r"(a0) : : "memory");  // cbo.flush (a0)
#else
  (void)a;
#endif
}

template <bool kFlush>
void cache_rows(const void* base, int rows, int row_bytes, int stride) {
  if (rows <= 0 || row_bytes <= 0) return;
  uintptr_t b = (uintptr_t)base;
  if (stride == row_bytes) {  // contiguous: one walk
    row_bytes *= rows;
    rows = 1;
  }
  uintptr_t last_done = ~(uintptr_t)0;
  for (int r = 0; r < rows; ++r) {
    uintptr_t s = (b + (uintptr_t)r * stride) & ~(kLine - 1);
    uintptr_t e = b + (uintptr_t)r * stride + row_bytes;
    for (; s < e; s += kLine) {
      if (s == last_done) continue;
      if (kFlush) cbo_flush_line(s); else cbo_clean_line(s);
      last_done = s;
    }
  }
}

// ---------------------------------------------------------------------------
// Scratch buffers for operands that violate the hardware alignment rules
// (e.g. attention: K = 125 or N = 125). Static: no dynamic allocation.
// ---------------------------------------------------------------------------
constexpr int kScratchBytes = 64 * 1024;
alignas(32) int8_t s_a[kScratchBytes];
alignas(32) int8_t s_b[kScratchBytes];
alignas(32) int8_t s_c[kScratchBytes];

// Ordering barrier between the cache walk and RUN. The template pipeline has
// no NPU admission gate (Lab 5 added one in PipelineCtrl.v): a cbo.flush may
// still be writing back in MEM when the next NPU instruction reaches EX. A load
// after the walk cannot complete until the D-cache is idle again (in-order
// LSU), and feeding its value into RUN's rs2 creates a load-use dependency, so
// RUN only issues after every preceding cache operation has finished.
volatile uint32_t s_sync_word = 0;
inline uintptr_t cache_sync_token() {
  uint32_t v = s_sync_word;
  __asm__ volatile("" : "+r"(v));
  return (uintptr_t)v;
}

inline int round_up(int x, int m) { return (x + m - 1) / m * m; }
inline bool aligned4(const void* p) { return ((uintptr_t)p & 3u) == 0; }

inline void copy_rows(int8_t* dst, int dst_ld, const int8_t* src, int src_ld,
                      int rows, int cols, int cols_padded, int8_t pad) {
  for (int r = 0; r < rows; ++r) {
    int8_t* d = dst + r * dst_ld;
    const int8_t* s = src + r * src_ld;
    int c = 0;
    for (; c < cols; ++c) d[c] = s[c];
    for (; c < cols_padded; ++c) d[c] = pad;
  }
}

inline uint32_t npu(uint32_t reg, uintptr_t rs1, uintptr_t rs2) {
  switch (reg) {  // funct7 must be an immediate in the .insn encoding
    case NPU_REG_A:     return cfu_raw_op(NPU_FUNCT3_GEMM, NPU_REG_A, rs1, rs2);
    case NPU_REG_B:     return cfu_raw_op(NPU_FUNCT3_GEMM, NPU_REG_B, rs1, rs2);
    case NPU_REG_C:     return cfu_raw_op(NPU_FUNCT3_GEMM, NPU_REG_C, rs1, rs2);
    case NPU_REG_DIM:   return cfu_raw_op(NPU_FUNCT3_GEMM, NPU_REG_DIM, rs1, rs2);
    case NPU_REG_OFF:   return cfu_raw_op(NPU_FUNCT3_GEMM, NPU_REG_OFF, rs1, rs2);
    case NPU_REG_QUANT: return cfu_raw_op(NPU_FUNCT3_GEMM, NPU_REG_QUANT, rs1, rs2);
    case NPU_REG_BIAS:  return cfu_raw_op(NPU_FUNCT3_GEMM, NPU_REG_BIAS, rs1, rs2);
    default:            return cfu_raw_op(NPU_FUNCT3_GEMM, NPU_CMD_RUN, rs1, rs2);
  }
}

}  // namespace

bool npu_gemm_int8(const int8_t* A, int lda, int32_t a_off,
                   const int8_t* B, int ldb, int32_t b_off, bool b_is_const,
                   const int32_t* bias, int8_t* C, int ldc,
                   int M, int N, int K, int32_t mult, int shift,
                   int32_t out_off, int32_t act_min, int32_t act_max) {
  if (M <= 0 || N <= 0 || K <= 0) return true;
  // Offsets are carried as int16 in hardware; requant limits per TFLM.
  if (a_off < -256 || a_off > 255 || b_off < -256 || b_off > 255 ||
      out_off < -32768 || out_off > 32767 || act_min < -128 || act_max > 127 ||
      mult < 0 || shift < -31 || shift > 30) {
    g_npu_gemm_stats.fallbacks++;
    return false;
  }
  // Row-tile M so A fits in the on-chip buffer.
  if (M > NPU_MAX_M) {
    for (int m0 = 0; m0 < M; m0 += NPU_MAX_M) {
      int mm = (M - m0 < NPU_MAX_M) ? (M - m0) : NPU_MAX_M;
      if (!npu_gemm_int8(A + m0 * lda, lda, a_off, B, ldb, b_off, b_is_const,
                         bias, C + m0 * ldc, ldc, mm, N, K, mult, shift,
                         out_off, act_min, act_max))
        return false;
    }
    return true;
  }

  const int Kp = round_up(K, 4);
  const int Np = round_up(N, NPU_TN);
  if (Kp > NPU_MAX_K) { g_npu_gemm_stats.fallbacks++; return false; }

  bool copy_a = !aligned4(A) || (lda & 3) || (K & 3);
  bool copy_b = !aligned4(B) || (ldb & 3) || (K & 3) || (N != Np);
  // C rows are written as TN-byte bursts: base and ldc must be TN-aligned so a
  // burst never crosses a 4 KiB boundary.
  bool copy_c = ((uintptr_t)C % NPU_TN) || (ldc % NPU_TN) || (N != Np);

  // K padding must contribute zero: pad A with -a_off (or B with -b_off).
  int8_t pad_a = 0, pad_b = 0;
  if (K & 3) {
    if (-a_off >= -128 && -a_off <= 127) {
      pad_a = (int8_t)(-a_off);
    } else if (-b_off >= -128 && -b_off <= 127) {
      pad_b = (int8_t)(-b_off);
    } else {
      g_npu_gemm_stats.fallbacks++;
      return false;
    }
  }
  if ((copy_a && M * Kp > kScratchBytes) || (copy_b && Np * Kp > kScratchBytes) ||
      (copy_c && M * Np > kScratchBytes)) {
    g_npu_gemm_stats.fallbacks++;
    return false;
  }

  const int8_t* a = A; int a_ld = lda;
  const int8_t* b = B; int b_ld = ldb;
  int8_t* c = C;       int c_ld = ldc;
  if (copy_a) {
    copy_rows(s_a, Kp, A, lda, M, K, Kp, pad_a);
    a = s_a; a_ld = Kp;
  }
  if (copy_b) {
    copy_rows(s_b, Kp, B, ldb, N, K, Kp, pad_b);
    for (int r = N; r < Np; ++r)
      for (int k = 0; k < Kp; ++k) s_b[r * Kp + k] = 0;
    b = s_b; b_ld = Kp;
    b_is_const = false;
  }
  if (copy_c) { c = s_c; c_ld = Np; }

  // Cache maintenance.
  cache_rows<false>(a, M, Kp, a_ld);
  if (!b_is_const) cache_rows<false>(b, Np, Kp, b_ld);
  cache_rows<true>(c, M, Np, c_ld);

  npu(NPU_REG_A, (uintptr_t)a, (uintptr_t)a_ld);
  npu(NPU_REG_B, (uintptr_t)b, (uintptr_t)b_ld);
  npu(NPU_REG_C, (uintptr_t)c, (uintptr_t)c_ld);
  npu(NPU_REG_DIM, (uintptr_t)((uint32_t)M | ((uint32_t)Np << 16)), (uintptr_t)Kp);
  npu(NPU_REG_OFF,
      (uintptr_t)(((uint32_t)a_off & 0xFFFFu) | ((uint32_t)b_off << 16)),
      (uintptr_t)(((uint32_t)out_off & 0xFFFFu) | (((uint32_t)act_min & 0xFFu) << 16) |
                  (((uint32_t)act_max & 0xFFu) << 24)));
  npu(NPU_REG_QUANT, (uintptr_t)(uint32_t)mult, (uintptr_t)(int32_t)shift);
  npu(NPU_REG_BIAS, (uintptr_t)bias, 0);
  npu(NPU_CMD_RUN, 0, cache_sync_token());  // rs2 ignored by hardware

  if (copy_c) {
    for (int r = 0; r < M; ++r) {
      int8_t* d = C + r * ldc;
      const int8_t* s = s_c + r * Np;
      for (int n = 0; n < N; ++n) d[n] = s[n];
    }
  }
  g_npu_gemm_stats.calls++;
  g_npu_gemm_stats.macs += (uint64_t)M * N * K;
  return true;
}
