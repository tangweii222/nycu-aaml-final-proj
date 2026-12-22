#include "npu_cp.h"

#include <stdint.h>

#include "cfu.h"
#include "npu_cache.h"

NpuCpStats g_npu_cp_stats = {0, 0, 0, 0, 0};

namespace {

// D-cache maintenance (Zicbom), as in npu_gemm.cc / npu_ew.cc: the NPU's AXI
// master bypasses the write-back D-cache.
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
void cache_range(const void* p, uint32_t bytes) {
  if (npu_cache_use_walk(kFlush, (uint32_t)bytes)) {
    npu_dcache_clean_all();
    return;
  }
  if (bytes == 0) return;
  uintptr_t s = (uintptr_t)p & ~(kLine - 1);
  const uintptr_t e = (uintptr_t)p + (uintptr_t)bytes;
  for (; s < e; s += kLine) {
    if (kFlush) cbo_flush_line(s); else cbo_clean_line(s);
  }
}

// RUN must not issue before the last cache operation has finished: a load
// after the walk feeds RUN's rs2 (see npu_gemm.cc). The word may sit in
// .sbss, which crt0 does not clear, so its value is forced to 0 after the load.
volatile uint32_t s_cp_sync_word = 0;
inline uintptr_t cache_sync_token() {
  uint32_t v = s_cp_sync_word;
#if defined(__riscv)
  __asm__ volatile("and %0, %0, zero" : "+r"(v));
#else
  __asm__ volatile("" : "+r"(v));
  v = 0;
#endif
  return (uintptr_t)v;
}

inline bool mul4(uintptr_t v) { return (v & 3u) == 0; }

}  // namespace

bool npu_cp_ok(const void* dst, const void* src, uint32_t len, uint32_t rows,
               uint32_t spitch, uint32_t dpitch) {
  if (len < 4 || rows < 1 || rows > NPU_CP_MAX_ROWS) return false;
  if (!mul4((uintptr_t)dst) || !mul4((uintptr_t)src) || !mul4(len) || !mul4(spitch) ||
      !mul4(dpitch))
    return false;
  // Each side becomes one long row when its rows are back to back.
  const uint64_t total = (uint64_t)len * rows;
  if (len > NPU_CP_MAX_LEN) return false;
  if (rows > 1 && (spitch == len || dpitch == len) && total > NPU_CP_MAX_LEN) return false;
  if (rows > 1 && (spitch < len || dpitch < len)) return false;   // rows must not overlap
  // source and destination ranges must not overlap
  const uint64_t s0 = (uintptr_t)src, s1 = s0 + (uint64_t)spitch * (rows - 1) + len;
  const uint64_t d0 = (uintptr_t)dst, d1 = d0 + (uint64_t)dpitch * (rows - 1) + len;
  return s1 <= d0 || d1 <= s0;
}

void npu_cp_cache(const void* src, uint32_t src_bytes, void* dst, uint32_t dst_bytes) {
  if (!npu_cache_walk_batch(npu_max_u32(src_bytes, dst_bytes))) {
    cache_range<false>(src, src_bytes);
    cache_range<true>(dst, dst_bytes);
  }
  g_npu_cp_stats.ops++;
}

void npu_cp_run(void* dst, const void* src, uint32_t len, uint32_t rows,
                uint32_t spitch, uint32_t dpitch) {
  uint32_t lr = len, rr = rows, lw = len, rw = rows;
  if (rows > 1 && spitch == len) { lr = len * rows; rr = 1; spitch = lr; }
  if (rows > 1 && dpitch == len) { lw = len * rows; rw = 1; dpitch = lw; }
  cfu_raw_op(NPU_FUNCT3_CP, 0, (uintptr_t)src, (uintptr_t)dst);
  cfu_raw_op(NPU_FUNCT3_CP, 1, (uintptr_t)lr, (uintptr_t)rr);
  cfu_raw_op(NPU_FUNCT3_CP, 2, (uintptr_t)lw, (uintptr_t)rw);
  cfu_raw_op(NPU_FUNCT3_CP, 3, (uintptr_t)spitch, (uintptr_t)dpitch);
  cfu_raw_op(NPU_FUNCT3_CP, 7, 0, cache_sync_token());
  g_npu_cp_stats.runs++;
}

bool npu_cp_copy(void* dst, const void* src, uint32_t n) {
  if (!npu_cp_ok(dst, src, n, 1, n, n)) {
    g_npu_cp_stats.rejects++;
    return false;
  }
  npu_cp_cache(src, n, dst, n);
  npu_cp_run(dst, src, n, 1, n, n);
  g_npu_cp_stats.kbytes += n >> 10;
  return true;
}

bool npu_cp_rowsum(const int8_t* src, uint32_t len, uint32_t rows, uint32_t pitch,
                   int32_t* sums) {
  if (len < 4 || len > NPU_CP_MAX_LEN || rows < 1 || rows > NPU_CP_MAX_ROWS) return false;
  if (!mul4((uintptr_t)src) || !mul4(len) || !mul4(pitch) || !mul4((uintptr_t)sums))
    return false;
  if (rows > 1 && pitch < len) return false;
  const uint32_t src_bytes = pitch * (rows - 1) + len;
  const uint64_t s0 = (uintptr_t)src, s1 = s0 + src_bytes;
  const uint64_t d0 = (uintptr_t)sums, d1 = d0 + 4ull * rows;
  if (!(s1 <= d0 || d1 <= s0)) return false;
  npu_cp_cache(src, src_bytes, sums, 4 * rows);
  // Rows stay rows here (no merging): each one is a separate sum.
  cfu_raw_op(NPU_FUNCT3_CP, 0, (uintptr_t)src, (uintptr_t)sums);
  cfu_raw_op(NPU_FUNCT3_CP, 1, (uintptr_t)len, (uintptr_t)rows);
  cfu_raw_op(NPU_FUNCT3_CP, 2, (uintptr_t)(4 * rows), 1);
  cfu_raw_op(NPU_FUNCT3_CP, 3, (uintptr_t)pitch, (uintptr_t)(4 * rows));
  cfu_raw_op(NPU_FUNCT3_CP, 6, 0, cache_sync_token());
  g_npu_cp_stats.sum_runs++;
  return true;
}
