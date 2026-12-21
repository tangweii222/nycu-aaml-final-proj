// NPU strided copy engine driver (Final Project BERT-Medium accelerator).
//
// The engine (NPU_CP in Platform/hw/srcs/NPU.v, CUSTOM-0 funct3 = 6) streams
// bytes in order from a read pattern to a write pattern:
//   read : rows_r rows of len_r bytes, row i at src + i * pitch_r
//   write: rows_w rows of len_w bytes, row j at dst + j * pitch_w
// Used for TRANSPOSE (multi-head split / merge) and large RESHAPE copies.
// RUN_SUM (funct7 6) reads the same way but turns every read row into one
// int32, the sum of its signed bytes, and writes those words (MEAN).
// Everything must be a multiple of 4 bytes; callers fall back to the CPU when
// npu_cp_ok() says no.
#ifndef PLATFORM_SW_PROJECT_NPU_CP_H_
#define PLATFORM_SW_PROJECT_NPU_CP_H_

#include <stdint.h>

#define NPU_FUNCT3_CP 6
#define NPU_CP_MAX_LEN 0xFFFFFC   // bytes of one row
#define NPU_CP_MAX_ROWS 0xFFFF

// True when rows of len bytes at src (pitch spitch) -> dst (pitch dpitch)
// meet the engine's rules.
bool npu_cp_ok(const void* dst, const void* src, uint32_t len, uint32_t rows,
               uint32_t spitch, uint32_t dpitch);

// D-cache maintenance before one or more npu_cp_run calls: cleans
// [src, src + src_bytes) and flushes [dst, dst + dst_bytes).
void npu_cp_cache(const void* src, uint32_t src_bytes, void* dst, uint32_t dst_bytes);

// dst row r = src row r, rows of len bytes. Requires npu_cp_ok() and a
// preceding npu_cp_cache() that covers both ranges. Returns when the data is
// in DDR.
void npu_cp_run(void* dst, const void* src, uint32_t len, uint32_t rows,
                uint32_t spitch, uint32_t dpitch);

// Contiguous copy of n bytes (cache maintenance included). False: not done.
bool npu_cp_copy(void* dst, const void* src, uint32_t n);

// sums[i] = sum of the signed bytes of row i, rows of len bytes at
// src + i * pitch (cache maintenance included; sums is read back from DDR).
// False: the rows do not meet the engine's rules, nothing was done.
bool npu_cp_rowsum(const int8_t* src, uint32_t len, uint32_t rows, uint32_t pitch,
                   int32_t* sums);

struct NpuCpStats {
  uint32_t ops;      // npu_cp_cache calls (one per TRANSPOSE / RESHAPE)
  uint32_t runs;     // RUN instructions
  uint32_t rejects;  // npu_cp_copy calls that fell back to the CPU
  uint32_t kbytes;   // KiB moved
  uint32_t sum_runs; // RUN_SUM instructions
};
extern NpuCpStats g_npu_cp_stats;

#endif  // PLATFORM_SW_PROJECT_NPU_CP_H_
