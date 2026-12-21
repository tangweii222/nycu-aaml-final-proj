#include "npu_sm.h"

#include <stddef.h>
#include <stdint.h>

#include "cfu.h"

NpuSmStats g_npu_sm_stats = {0, 0, 0};

namespace {

// D-cache maintenance (Zicbom), as in npu_gemm.cc / npu_ew.cc.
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
void cache_range(const void* p, int bytes) {
  if (bytes <= 0) return;
  uintptr_t s = (uintptr_t)p & ~(kLine - 1);
  const uintptr_t e = (uintptr_t)p + (uintptr_t)bytes;
  for (; s < e; s += kLine) {
    if (kFlush) cbo_flush_line(s); else cbo_clean_line(s);
  }
}

// The first engine command must not issue before the last cache operation has
// finished (see npu_gemm.cc): a load after the walk feeds its rs2.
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

alignas(32) int32_t s_tables[512];

}  // namespace

void npu_sm_begin(const int32_t* acc, const int32_t* exp, const int8_t* in,
                  int in_bytes, int8_t* out, int out_bytes) {
  for (int i = 0; i < 256; ++i) s_tables[i] = acc[i];
  for (int i = 0; i < 256; ++i) s_tables[256 + i] = exp[i];
  cache_range<false>(s_tables, sizeof(s_tables));
  cache_range<false>(in, in_bytes);
  cache_range<true>(out, out_bytes);
  cfu_raw_op(NPU_FUNCT3_SM, 0, (uintptr_t)s_tables, cache_sync_token());
  g_npu_sm_stats.ops++;
}

uint32_t npu_sm_stats(const int8_t* row, int depth) {
  g_npu_sm_stats.rows++;
  // + sync token: orders the command after a preceding fallback row's flush
  return cfu_raw_op(NPU_FUNCT3_SM, 1, (uintptr_t)row, (uintptr_t)depth + cache_sync_token());
}

void npu_sm_out(int8_t* row_out, int32_t sc, int shift) {
  cfu_raw_op(NPU_FUNCT3_SM, 2, (uintptr_t)shift, 0);
  cfu_raw_op(NPU_FUNCT3_SM, 3, (uintptr_t)row_out, (uintptr_t)(uint32_t)sc);
}

void npu_sm_cpu_row_done(int8_t* row_out, int depth) {
  g_npu_sm_stats.cpu_rows++;
  cache_range<true>(row_out, depth);
}
