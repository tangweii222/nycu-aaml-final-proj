#include "npu_ew.h"

#include <stddef.h>
#include <stdint.h>

#include "cfu.h"

NpuEwStats g_npu_ew_stats = {0, 0, 0};

namespace {

// D-cache maintenance (Zicbom), as in npu_gemm.cc: the NPU's AXI master
// bypasses the write-back D-cache, so inputs and tables are cleaned and the
// output is flushed (written back + invalidated) before RUN.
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

// RUN must not issue before the last cache operation has finished (see
// npu_gemm.cc): a load after the walk feeds RUN's rs2.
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

inline bool aligned4(const void* p) { return ((uintptr_t)p & 3u) == 0; }

bool operand_ok(const NpuEwOperand& o, int n) {
  if (o.p == nullptr) return false;
  switch (o.mode) {
    case kNpuEwFull: return o.len == n && aligned4(o.p);
    case kNpuEwCol:
    case kNpuEwRow: return o.len >= 1 && o.len <= NPU_EW_MAX_BUF;
    case kNpuEwScalar: return o.len == 1;
    default: return false;
  }
}

}  // namespace

bool npu_ew_int8(int op, const NpuEwOperand& a, const NpuEwOperand& b, int cols,
                 int8_t* out, int n, const int32_t* tables, int32_t mult,
                 int shift, int32_t out_off, int32_t act_min, int32_t act_max) {
  if (n <= 0 || (n & 3) || n >= (1 << 24) || cols <= 0 || cols > 0xFFFF ||
      !aligned4(out) || !operand_ok(a, n) || !operand_ok(b, n) || mult < 0 ||
      shift < -31 || shift > 30 || out_off < -32768 || out_off > 32767 ||
      act_min < -128 || act_max > 127 || op < 0 || op > 3) {
    g_npu_ew_stats.rejects++;
    return false;
  }
  for (int i = 0; i < 512; ++i) s_tables[i] = tables[i];

  cache_range<false>(s_tables, sizeof(s_tables));
  cache_range<false>(a.p, a.len);
  cache_range<false>(b.p, b.len);
  cache_range<true>(out, n);

  const uint32_t ctrl = (uint32_t)cols | ((uint32_t)op << 16) |
                        ((uint32_t)a.mode << 18) | ((uint32_t)b.mode << 20);
  cfu_raw_op(NPU_FUNCT3_EW, 0, (uintptr_t)a.p, (uintptr_t)b.p);
  cfu_raw_op(NPU_FUNCT3_EW, 1, (uintptr_t)out, (uintptr_t)n);
  cfu_raw_op(NPU_FUNCT3_EW, 2, (uintptr_t)ctrl, (uintptr_t)s_tables);
  cfu_raw_op(NPU_FUNCT3_EW, 3, (uintptr_t)(uint32_t)mult, (uintptr_t)(int32_t)shift);
  cfu_raw_op(NPU_FUNCT3_EW, 4, 0,
             (uintptr_t)(((uint32_t)out_off & 0xFFFFu) |
                         (((uint32_t)act_min & 0xFFu) << 16) |
                         (((uint32_t)act_max & 0xFFu) << 24)));
  cfu_raw_op(NPU_FUNCT3_EW, 5, (uintptr_t)(a.mode == kNpuEwFull ? 0 : a.len),
             (uintptr_t)(b.mode == kNpuEwFull ? 0 : b.len));
  cfu_raw_op(NPU_FUNCT3_EW, 7, 0, cache_sync_token());

  g_npu_ew_stats.calls++;
  g_npu_ew_stats.elems += (uint64_t)n;
  return true;
}

bool npu_ew_copy(int8_t* dst, const int8_t* src, int n) {
  // T1[v + 128] = v, T2 = 0; raw = v; MultiplyByQuantizedMultiplier(v, 2^30, 1)
  // = SRDHM(2v, 2^30) = v exactly for |v| <= 128; out_off 0, clamp [-128, 127].
  static int32_t tables[512];
  static const int8_t zero = 0;
  if (tables[0] != -128) {
    for (int v = 0; v < 256; ++v) tables[v] = v - 128;
    for (int v = 0; v < 256; ++v) tables[256 + v] = 0;
  }
  const NpuEwOperand a = {src, kNpuEwFull, n};
  const NpuEwOperand b = {&zero, kNpuEwScalar, 1};
  // cols only matters for COL / ROW operands
  return npu_ew_int8(kNpuEwAdd, a, b, 1, dst, n, tables, 1 << 30, 1, 0, -128, 127);
}
