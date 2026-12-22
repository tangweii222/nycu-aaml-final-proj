#include "npu_gemm.h"

#include <stddef.h>
#include <stdint.h>

#include "cfu.h"
#include "npu_cache.h"
#if NPU_OP_PROFILE
#include "perf.h"
#define PROF_T() perf_get_mcycle64()
#else
#define PROF_T() 0ull
#endif

NpuGemmStats g_npu_gemm_stats = {0, 0, 0, 0, 0, 0, 0};

#if NPU_OP_PROFILE
// Profile builds only: cache-walk / RUN cycles per (M, N, K) shape.
namespace {
struct ShapeProf { int M, N, K; uint32_t calls; uint64_t t_cache, t_run; };
constexpr int kMaxShapes = 16;
// Count and table in one >8-byte object: it goes to .bss, which crt0 clears
// (a lone int would go to .sbss, which the template crt0 does not clear).
struct ShapeTable { ShapeProf e[kMaxShapes]; int n; };
ShapeTable s_shapes;
void shape_add(int M, int N, int K, uint64_t tc, uint64_t tr) {
  for (int i = 0; i < s_shapes.n; ++i) {
    ShapeProf& e = s_shapes.e[i];
    if (e.M == M && e.N == N && e.K == K) { e.calls++; e.t_cache += tc; e.t_run += tr; return; }
  }
  if (s_shapes.n < kMaxShapes) s_shapes.e[s_shapes.n++] = {M, N, K, 1, tc, tr};
}
}  // namespace
#endif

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
  if (npu_cache_use_walk(kFlush, (uint32_t)rows * (uint32_t)row_bytes)) {
    npu_dcache_clean_all();  // one walk (npu_cache.h)
    return;
  }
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
// Scratch buffer for B when N is not a multiple of TN and reading TN-1 rows
// past B would be more than 16 KiB. Static: no dynamic allocation.
// ---------------------------------------------------------------------------
constexpr int kScratchBytes = 64 * 1024;
alignas(32) int8_t s_b[kScratchBytes];

// Ordering barrier between the cache walk and RUN. The template pipeline has
// no NPU admission gate (Lab 5 added one in PipelineCtrl.v): a cbo.flush may
// still be writing back in MEM when the next NPU instruction reaches EX. A load
// after the walk cannot complete until the D-cache is idle again (in-order
// LSU), and feeding its value into RUN's rs2 creates a load-use dependency, so
// RUN only issues after every preceding cache operation has finished.
// s_sync_word is a 4-byte global, so GCC puts it in .sbss, which the
// template's crt0 does not clear: its value is whatever DDR held at boot.
// Only the load matters (ordering); its value is forced to 0 after the load,
// so tokens added to operands (e.g. the softmax row length) stay exact.
volatile uint32_t s_sync_word = 0;
inline uintptr_t cache_sync_token() {
  uint32_t v = s_sync_word;
#if defined(__riscv)
  __asm__ volatile("and %0, %0, zero" : "+r"(v));
#else
  __asm__ volatile("" : "+r"(v));
  v = 0;
#endif
  return (uintptr_t)v;
}

inline int round_up(int x, int m) { return (x + m - 1) / m * m; }
inline bool aligned4(const void* p) { return ((uintptr_t)p & 3u) == 0; }

// Little-endian funnel shift: the 4 bytes starting `sh` bytes into w0:w1.
inline uint32_t funnel(uint32_t w0, uint32_t w1, int sh) {
  return sh ? ((w0 >> (8 * sh)) | (w1 << (32 - 8 * sh))) : w0;
}

// dst (4-byte aligned rows) <- src (any alignment): `cols` bytes per row, then
// pad up to cols_padded (a multiple of 4). Word stores; an unaligned source is
// read as aligned words and funnel-shifted (reads at most 3 bytes past a row,
// never past the next aligned word).
inline void copy_rows(int8_t* dst, int dst_ld, const int8_t* src, int src_ld,
                      int rows, int cols, int cols_padded, int8_t pad) {
  const int full = cols >> 2;
  const int tail = cols & 3;
  const uint32_t padw = 0x01010101u * (uint8_t)pad;
  for (int r = 0; r < rows; ++r) {
    uint32_t* d = reinterpret_cast<uint32_t*>(dst + r * dst_ld);
    const int8_t* s = src + r * src_ld;
    const int sh = (int)((uintptr_t)s & 3u);
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(s - sh);
    int i = 0;
    if (sh == 0) {
      for (; i + 2 <= full; i += 2) { d[i] = sw[i]; d[i + 1] = sw[i + 1]; }
      for (; i < full; ++i) d[i] = sw[i];
    } else {
      uint32_t w0 = sw[0];
      for (; i < full; ++i) {
        const uint32_t w1 = sw[i + 1];
        d[i] = funnel(w0, w1, sh);
        w0 = w1;
      }
    }
    if (tail) {
      uint32_t w = padw;
      for (int k = 0; k < tail; ++k)
        w = (w & ~(0xFFu << (8 * k))) | ((uint32_t)(uint8_t)s[4 * full + k] << (8 * k));
      d[i++] = w;
    }
    for (; i < (cols_padded >> 2); ++i) d[i] = padw;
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
  if (Kp > NPU_MAX_K || N > 4095) { g_npu_gemm_stats.fallbacks++; return false; }

  // The engine reads A / B rows at any byte address and any K (it pads the
  // last word of a row with -a_off / -b_off) and writes only the first N
  // columns of each C row with byte strobes, so operands are used in place.
  // The one copy left: N not a multiple of TN makes the engine read up to TN-1
  // rows past B (their outputs are masked); if that is more than 16 KiB the
  // rows go through a scratch copy instead.
  // Up to 16 KiB is safe: every operand is in .rodata / .bss / the tensor
  // arena, which the linker script (runtime/linker.ld) follows with the 64 MB
  // heap and 64 MB stack, all DDR; reads there have no side effects.
  // (TN = 12: FFN2's B, N = 512 -> 516 rows of 2048 B, reads 8 KiB past it.)
  const bool b_overread_ok = (Np - N) * ldb <= 16384;
  bool copy_b = (N != Np && !b_overread_ok);
  // K padding must contribute zero: -a_off or -b_off must be an int8.
  if ((K & 3) && !(-a_off >= -128 && -a_off <= 127) && !(-b_off >= -128 && -b_off <= 127)) {
    g_npu_gemm_stats.fallbacks++;
    return false;
  }
  if (copy_b && Np * Kp > kScratchBytes) {
    g_npu_gemm_stats.fallbacks++;
    return false;
  }

  uint64_t t0 = PROF_T();
  const int8_t* b = B; int b_ld = ldb;
  if (copy_b) {
    copy_rows(s_b, Kp, B, ldb, N, K, Kp, 0);
    for (int r = N; r < Np; ++r)
      for (int k = 0; k < Kp; ++k) s_b[r * Kp + k] = 0;
    b = s_b; b_ld = Kp;
    b_is_const = false;
  }

  uint64_t t1 = PROF_T();
  // Cache maintenance.
  {
    const uint32_t a_bytes = (uint32_t)M * (uint32_t)K;
    const uint32_t b_bytes = b_is_const ? 0u : (uint32_t)Np * (uint32_t)K;
    const uint32_t c_bytes = (uint32_t)M * (uint32_t)N;
    if (!npu_cache_walk_batch(npu_max_u32(npu_max_u32(a_bytes, b_bytes), c_bytes))) {
      cache_rows<false>(A, M, K, lda);
      if (!b_is_const) cache_rows<false>(b, Np, K, b_ld);
      cache_rows<true>(C, M, N, ldc);
    }
  }

  uint64_t t2 = PROF_T();
  npu(NPU_REG_A, (uintptr_t)A, (uintptr_t)lda);
  npu(NPU_REG_B, (uintptr_t)b, (uintptr_t)b_ld);
  npu(NPU_REG_C, (uintptr_t)C, (uintptr_t)ldc);
  npu(NPU_REG_DIM, (uintptr_t)((uint32_t)M | ((uint32_t)Np << 16)),
      (uintptr_t)((uint32_t)K | ((uint32_t)N << 16)));
  npu(NPU_REG_OFF,
      (uintptr_t)(((uint32_t)a_off & 0xFFFFu) | ((uint32_t)b_off << 16)),
      (uintptr_t)(((uint32_t)out_off & 0xFFFFu) | (((uint32_t)act_min & 0xFFu) << 16) |
                  (((uint32_t)act_max & 0xFFu) << 24)));
  npu(NPU_REG_QUANT, (uintptr_t)(uint32_t)mult, (uintptr_t)(int32_t)shift);
  npu(NPU_REG_BIAS, (uintptr_t)bias, 0);
  npu(NPU_CMD_RUN, 0, cache_sync_token());  // rs2 ignored by hardware
  uint64_t t3 = PROF_T();

  uint64_t t4 = PROF_T();
  g_npu_gemm_stats.t_copy_in += t1 - t0;
  g_npu_gemm_stats.t_cache += t2 - t1;
  g_npu_gemm_stats.t_run += t3 - t2;
  g_npu_gemm_stats.t_copy_out += t4 - t3;
  g_npu_gemm_stats.calls++;
  g_npu_gemm_stats.macs += (uint64_t)M * N * K;
#if NPU_OP_PROFILE
  shape_add(M, N, K, t2 - t1, t3 - t2);
#endif
  return true;
}

#if NPU_OP_PROFILE
#include <stdio.h>
void npu_gemm_print_shapes() {
  printf("---- NPU GEMM per shape (M N K: calls cache run run/call MAC/cyc*10) ----\n");
  for (int i = 0; i < s_shapes.n; ++i) {
    const ShapeProf& e = s_shapes.e[i];
    const uint64_t per = e.t_run / e.calls;
    const uint64_t mpc10 = per ? (uint64_t)e.M * e.N * e.K * 10 / per : 0;
    printf("gemm %d %d %d: %u %lu %lu %lu %lu\n", e.M, e.N, e.K, (unsigned)e.calls,
           (unsigned long)e.t_cache, (unsigned long)e.t_run, (unsigned long)per,
           (unsigned long)mpc10);
  }
}

// Synthetic shapes (RUN cycles only, median of 3) to separate DDR latency
// effects: rows of A, C row segments, K depth. Static buffers, profile only.
namespace {
alignas(32) int8_t s_mb_a[128 * 1024];
alignas(32) int8_t s_mb_b[512 * 512];
alignas(32) int8_t s_mb_c[128 * 512];
}  // namespace
void npu_gemm_microbench() {
  struct { const char* n; int M, N, K, ldc; } sh[] = {
      {"qk_direct", 125, 125, 64, 125},
      {"qk_alignC", 125, 128, 64, 128},
      {"k256", 125, 128, 256, 128},
      {"k1024", 125, 128, 1024, 128},
      {"m32", 32, 128, 64, 128},
      {"m8", 8, 128, 64, 128},
      {"n512", 125, 512, 64, 512},
      {"n8", 125, 8, 64, 8},
      {"fc512", 125, 512, 512, 512},
  };
  for (int i = 0; i < (int)sizeof(s_mb_a); ++i) s_mb_a[i] = (int8_t)(i * 7);
  for (int i = 0; i < (int)sizeof(s_mb_b); ++i) s_mb_b[i] = (int8_t)(i * 13);
  printf("---- NPU GEMM microbench (RUN cycles, min of 3) ----\n");
  for (auto& x : sh) {
    uint64_t best = ~0ull;
    for (int r = 0; r < 3; ++r) {
      const uint64_t before = g_npu_gemm_stats.t_run;
      npu_gemm_int8(s_mb_a, x.K, 3, s_mb_b, x.K, -2, false, nullptr, s_mb_c, x.ldc,
                    x.M, x.N, x.K, 1518500250, -9, -3, -128, 127);
      const uint64_t d = g_npu_gemm_stats.t_run - before;
      if (d < best) best = d;
    }
    printf("mb %-10s %d %d %d: %lu\n", x.n, x.M, x.N, x.K, (unsigned long)best);
  }
}
#endif
