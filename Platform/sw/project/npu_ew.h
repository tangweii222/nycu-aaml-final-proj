// NPU element-wise engine driver (Final Project BERT-Medium accelerator).
//
// For 0 <= i < n, with c = i % cols and r = i / cols:
//   a = A[ia], b = B[ib]  (operand index by mode: FULL i, COL c, ROW r, SCALAR 0)
//   raw = T1[a] + T2[b] | T1[a] - T2[b] | T1[a] * T2[b] | (T1[a] - T2[b])^2
//   out[i] = clamp(MultiplyByQuantizedMultiplier(raw, mult, shift) + out_off,
//                  act_min, act_max)
// T1/T2 are 256-entry int32 tables (index = int8 value + 128) built by the
// caller with the exact TFLM per-input arithmetic (fast_ops.cc), so the result
// is TFLM's int8 ADD / SUB / MUL / SQUARED_DIFFERENCE bit for bit.
// Returns false (nothing done) when the hardware rules are not met; the caller
// then runs its CPU path.
#ifndef PLATFORM_SW_PROJECT_NPU_EW_H_
#define PLATFORM_SW_PROJECT_NPU_EW_H_

#include <stdint.h>

#define NPU_FUNCT3_EW 4
#define NPU_EW_MAX_BUF 2044   // bytes of a COL / ROW operand buffer

enum NpuEwOp { kNpuEwAdd = 0, kNpuEwSub = 1, kNpuEwMul = 2, kNpuEwSqDiff = 3 };
enum NpuEwMode { kNpuEwFull = 0, kNpuEwCol = 1, kNpuEwRow = 2, kNpuEwScalar = 3 };

struct NpuEwOperand {
  const int8_t* p;
  int mode;   // NpuEwMode
  int len;    // bytes read by the engine (n for FULL)
};

// tables: 512 int32, T1 then T2. Must stay valid until the call returns.
bool npu_ew_int8(int op, const NpuEwOperand& a, const NpuEwOperand& b, int cols,
                 int8_t* out, int n, const int32_t* tables, int32_t mult,
                 int shift, int32_t out_off, int32_t act_min, int32_t act_max);

// dst[i] = src[i] for n bytes on the element-wise engine (ADD with identity
// tables and an exact x1 requant). Needs n % 4 == 0 and 4-byte aligned
// pointers; returns false otherwise (caller copies on the CPU).
bool npu_ew_copy(int8_t* dst, const int8_t* src, int n);

struct NpuEwStats {
  uint32_t calls;
  uint32_t rejects;
  uint64_t elems;
};
extern NpuEwStats g_npu_ew_stats;

#endif  // PLATFORM_SW_PROJECT_NPU_EW_H_
