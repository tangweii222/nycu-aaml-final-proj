// C functional model of the GEMM NPU (CUSTOM-0, funct3 = NPU_FUNCT3_GEMM).
// Replaces Platform/sw/app/software_cfu.cc in the host simulator. It enforces
// the same alignment / size rules as NPU.v so driver bugs show up on the host,
// and its requantization is the reference the RTL testbench compares against.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "npu_cp.h"
#include "npu_ew.h"
#include "npu_gemm.h"
#include "npu_sm.h"
#include "npu_ref.h"
#include "software_cfu.h"

namespace {
struct Regs {
  uintptr_t a, b, c, bias;
  uint32_t lda, ldb, ldc, M, N, K, Nr;   // N: tiles (multiple of TN), Nr: real N
  int32_t a_off, b_off, out_off, act_min, act_max, mult, shift;
} r;
uint64_t g_runs = 0, g_macs = 0;

[[noreturn]] void die(const char* why) {
  fprintf(stderr, "NPU model: illegal RUN: %s (M=%u N=%u K=%u lda=%u ldb=%u ldc=%u)\n",
          why, r.M, r.N, r.K, r.lda, r.ldb, r.ldc);
  abort();
}

void run() {
  // A / B / C may start at any byte, any row strides, any K (the hardware pads
  // the last word with -offset); only the first Nr columns of C are written.
  if (r.bias & 3) die("unaligned bias");
  if (r.M == 0 || r.M > NPU_MAX_M) die("M out of range");
  if (r.K == 0 || r.K > NPU_MAX_K) die("K out of range");
  if (r.N == 0 || r.N % NPU_TN) die("N not multiple of TN");
  if (r.Nr == 0 || r.Nr > r.N || r.N - r.Nr >= NPU_TN) die("real N out of range");
  if ((r.K & 3) && (int8_t)(-r.a_off) + r.a_off != 0 && (int8_t)(-r.b_off) + r.b_off != 0)
    die("K % 4 != 0 but neither -a_off nor -b_off fits in int8");
  npu_ref_gemm((const int8_t*)r.a, r.lda, r.a_off, (const int8_t*)r.b, r.ldb, r.b_off,
               (const int32_t*)r.bias, (int8_t*)r.c, r.ldc, r.M, r.Nr, r.K, r.mult,
               r.shift, r.out_off, r.act_min, r.act_max);
  g_runs++;
  g_macs += (uint64_t)r.M * r.Nr * r.K;
}

// ---- element-wise engine (funct3 = NPU_FUNCT3_EW), same rules as NPU_EW ----
struct EwRegs {
  uintptr_t a, b, c, tab;
  uint32_t n, cols, op, ma, mb, lena, lenb;
  int32_t mult, shift, out_off, act_min, act_max;
} e;
uint64_t g_ew_runs = 0, g_ew_elems = 0;

[[noreturn]] void ew_die(const char* why) {
  fprintf(stderr, "NPU model: illegal EW RUN: %s (n=%u cols=%u op=%u ma=%u mb=%u)\n",
          why, e.n, e.cols, e.op, e.ma, e.mb);
  abort();
}

void ew_run() {
  if (e.n == 0 || (e.n & 3) || (e.c & 3) || (e.tab & 3)) ew_die("n / C / table alignment");
  if (e.cols == 0) ew_die("cols");
  auto check = [](uint32_t mode, uintptr_t base, uint32_t len) {
    if (mode == 0 && (base & 3)) ew_die("FULL operand unaligned");
    if (mode != 0 && (len == 0 || len > NPU_EW_MAX_BUF)) ew_die("buffer length");
  };
  check(e.ma, e.a, e.lena);
  check(e.mb, e.b, e.lenb);
  const int32_t* t1 = (const int32_t*)e.tab;
  const int32_t* t2 = t1 + 256;
  for (uint32_t i = 0; i < e.n; ++i) {
    const uint32_t col = i % e.cols, row = i / e.cols;
    auto idx = [&](uint32_t m, uint32_t len) -> uint32_t {
      uint32_t k = m == 0 ? i : m == 1 ? col : m == 2 ? row : 0;
      if (m != 0 && k >= len) ew_die("buffer index out of range");
      return k;
    };
    const int8_t a = ((const int8_t*)e.a)[idx(e.ma, e.lena)];
    const int8_t b = ((const int8_t*)e.b)[idx(e.mb, e.lenb)];
    const uint32_t x = (uint32_t)t1[a + 128], y = (uint32_t)t2[b + 128];
    uint32_t raw;
    switch (e.op) {
      case 0: raw = x + y; break;
      case 1: raw = x - y; break;
      case 2: raw = x * y; break;
      default: { uint32_t d = x - y; raw = d * d; }
    }
    int32_t v = npu_ref_requant((int32_t)raw, e.mult, e.shift) + e.out_off;
    v = v < e.act_min ? e.act_min : v;
    v = v > e.act_max ? e.act_max : v;
    ((int8_t*)e.c)[i] = (int8_t)v;
  }
  g_ew_runs++;
  g_ew_elems += e.n;
}
// ---- strided copy engine (funct3 = NPU_FUNCT3_CP), same rules as NPU_CP ----
struct CpRegs {
  uintptr_t src, dst;
  uint32_t lr, rr, lw, rw, pr, pw;
} cp;
uint64_t g_cp_runs = 0, g_cp_bytes = 0;
[[noreturn]] void cp_die(const char* why) {
  fprintf(stderr, "NPU model: illegal CP RUN: %s (lr=%u rr=%u pr=%u lw=%u rw=%u pw=%u)\n", why,
          cp.lr, cp.rr, cp.pr, cp.lw, cp.rw, cp.pw);
  abort();
}
void cp_run() {
  if ((cp.src | cp.dst | cp.lr | cp.lw | cp.pr | cp.pw) & 3)
    cp_die("not a multiple of 4");
  if (cp.lr < 4 || cp.lw < 4 || cp.lr >= (1u << 24) || cp.lw >= (1u << 24)) cp_die("length");
  if (cp.rr < 1 || cp.rw < 1 || cp.rr > 0xFFFF || cp.rw > 0xFFFF) cp_die("rows");
  if ((uint64_t)cp.lr * cp.rr != (uint64_t)cp.lw * cp.rw) cp_die("read / write totals differ");
  const uint64_t s1 = cp.src + (uint64_t)cp.pr * (cp.rr - 1) + cp.lr;
  const uint64_t d1 = cp.dst + (uint64_t)cp.pw * (cp.rw - 1) + cp.lw;
  if (!(s1 <= cp.dst || d1 <= cp.src)) cp_die("source and destination overlap");
  std::vector<int8_t> stream;
  stream.reserve((size_t)cp.lr * cp.rr);
  for (uint32_t i = 0; i < cp.rr; ++i) {
    const int8_t* p = (const int8_t*)(cp.src + (uintptr_t)i * cp.pr);
    stream.insert(stream.end(), p, p + cp.lr);
  }
  size_t k = 0;
  for (uint32_t j = 0; j < cp.rw; ++j) {
    memcpy((int8_t*)(cp.dst + (uintptr_t)j * cp.pw), &stream[k], cp.lw);
    k += cp.lw;
  }
  g_cp_runs++;
  g_cp_bytes += stream.size();
}

// RUN_SUM: each read row -> one int32 (sum of its signed bytes), the rr words
// are the write stream. Same address rules as RUN.
uint64_t g_cp_sum_runs = 0;
void cp_sum_run() {
  if ((cp.src | cp.dst | cp.lr | cp.lw | cp.pr | cp.pw) & 3)
    cp_die("RUN_SUM: not a multiple of 4");
  if (cp.lr < 4 || cp.lw < 4 || cp.lr >= (1u << 24) || cp.lw >= (1u << 24)) cp_die("RUN_SUM: length");
  if (cp.rr < 1 || cp.rw < 1 || cp.rr > 0xFFFF || cp.rw > 0xFFFF) cp_die("RUN_SUM: rows");
  if ((uint64_t)cp.lw * cp.rw != 4ull * cp.rr) cp_die("RUN_SUM: write total != 4 * rows");
  const uint64_t s1 = cp.src + (uint64_t)cp.pr * (cp.rr - 1) + cp.lr;
  const uint64_t d1 = cp.dst + (uint64_t)cp.pw * (cp.rw - 1) + cp.lw;
  if (!(s1 <= cp.dst || d1 <= cp.src)) cp_die("RUN_SUM: source and destination overlap");
  std::vector<int32_t> sums(cp.rr);
  for (uint32_t i = 0; i < cp.rr; ++i) {
    const int8_t* p = (const int8_t*)(cp.src + (uintptr_t)i * cp.pr);
    int32_t t = 0;
    for (uint32_t b = 0; b < cp.lr; ++b) t += p[b];
    sums[i] = t;
  }
  const uint8_t* st = (const uint8_t*)sums.data();
  size_t k = 0;
  for (uint32_t j = 0; j < cp.rw; ++j) {
    memcpy((int8_t*)(cp.dst + (uintptr_t)j * cp.pw), st + k, cp.lw);
    k += cp.lw;
  }
  g_cp_sum_runs++;
}

// ---- softmax row engine (funct3 = NPU_FUNCT3_SM), same rules as NPU_SM ----
struct SmState {
  int32_t tab[512];        // acc | exp, snapshot taken by command 0
  bool tab_ok = false, row_ok = false;
  const int8_t* row = nullptr;
  uint32_t depth = 0, shift = 0;
  int32_t mx = -128;
} sm;
uint64_t g_sm_rows = 0;

[[noreturn]] void sm_die(const char* why) {
  fprintf(stderr, "NPU model: illegal SM command: %s (D=%u)\n", why, sm.depth);
  abort();
}

uint32_t sm_cmd(uint32_t funct7, CfuWord rs1, CfuWord rs2) {
  switch (funct7) {
    case 0: {
      if (rs1 & 3) sm_die("table unaligned");
      const int32_t* t = (const int32_t*)rs1;
      for (int i = 0; i < 512; ++i) sm.tab[i] = t[i];
      sm.tab_ok = true;
      return 0;
    }
    case 1: {
      sm.row = (const int8_t*)rs1;
      sm.depth = (uint32_t)rs2 & 0x3FF;
      if (!sm.tab_ok) sm_die("STATS before table load");
      if (sm.depth == 0 || sm.depth > NPU_SM_MAX_D) sm_die("depth");
      sm.mx = -128;
      for (uint32_t i = 0; i < sm.depth; ++i) if (sm.row[i] > sm.mx) sm.mx = sm.row[i];
      uint32_t sum = 0;
      for (uint32_t i = 0; i < sm.depth; ++i) sum += (uint32_t)sm.tab[(sm.mx - sm.row[i]) & 255];
      sm.row_ok = true;
      g_sm_rows++;
      return sum;
    }
    case 2: sm.shift = (uint32_t)rs1 & 31; return 0;
    case 3: {
      if (!sm.row_ok) sm_die("OUT without STATS");
      const uint32_t sc = (uint32_t)rs2 & 0x7FFFFFFFu;
      int8_t* y = (int8_t*)rs1;
      for (uint32_t i = 0; i < sm.depth; ++i) {
        const int32_t e = sm.tab[256 + ((sm.mx - sm.row[i]) & 255)];
        if (e < 0) sm_die("negative exp table entry");
        const uint64_t p = (uint64_t)(uint32_t)e * sc;
        const uint32_t h = (uint32_t)((p + (1ull << 30)) >> 31);
        const uint32_t mask = sm.shift ? ((1u << sm.shift) - 1) : 0;
        const uint32_t u = (h >> sm.shift) + (((h & mask) > (mask >> 1)) ? 1 : 0);
        const int v = (int)u - 128;
        y[i] = (int8_t)(v > 127 ? 127 : v);
      }
      return 0;
    }
    default: return 0;
  }
}
}  // namespace

uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1, CfuWord rs2) {
  if (funct3 == NPU_FUNCT3_EW) {
    switch (funct7) {
      case 0: e.a = rs1; e.b = rs2; break;
      case 1: e.c = rs1; e.n = (uint32_t)rs2 & 0xFFFFFF; break;
      case 2: e.cols = rs1 & 0xFFFF; e.op = (rs1 >> 16) & 3; e.ma = (rs1 >> 18) & 3;
              e.mb = (rs1 >> 20) & 3; e.tab = rs2; break;
      case 3: e.mult = (int32_t)rs1; e.shift = (int32_t)rs2; break;
      case 4: e.out_off = (int16_t)(rs2 & 0xFFFF); e.act_min = (int8_t)((rs2 >> 16) & 0xFF);
              e.act_max = (int8_t)((rs2 >> 24) & 0xFF); break;
      case 5: e.lena = rs1 & 0xFFF; e.lenb = rs2 & 0xFFF; break;
      case 7: ew_run(); break;
      default: break;
    }
    return 0;
  }
  if (funct3 == NPU_FUNCT3_SM) return sm_cmd(funct7, rs1, rs2);
  if (funct3 == NPU_FUNCT3_CP) {
    switch (funct7) {
      case 0: cp.src = rs1; cp.dst = rs2; break;
      case 1: cp.lr = (uint32_t)rs1; cp.rr = (uint32_t)rs2; break;
      case 2: cp.lw = (uint32_t)rs1; cp.rw = (uint32_t)rs2; break;
      case 3: cp.pr = (uint32_t)rs1; cp.pw = (uint32_t)rs2; break;
      case 6: cp_sum_run(); break;
      case 7: cp_run(); break;
      default: break;
    }
    return 0;
  }
  if (funct3 != NPU_FUNCT3_GEMM) return 0;
  switch (funct7) {
    case NPU_REG_A: r.a = rs1; r.lda = (uint32_t)rs2; break;
    case NPU_REG_B: r.b = rs1; r.ldb = (uint32_t)rs2; break;
    case NPU_REG_C: r.c = rs1; r.ldc = (uint32_t)rs2; break;
    case NPU_REG_DIM:
      r.M = rs1 & 0xFF; r.N = (rs1 >> 16) & 0xFFFF; r.K = (uint32_t)rs2 & 0xFFF;
      r.Nr = ((uint32_t)rs2 >> 16) & 0xFFF;
      if (r.Nr == 0) r.Nr = r.N;
      break;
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
  printf("NPU model: %llu CP runs, %.1f MB copied; driver rejects=%u\n",
         (unsigned long long)g_cp_runs, g_cp_bytes / 1e6, g_npu_cp_stats.rejects);
  printf("NPU model: %llu CP RUN_SUM runs\n", (unsigned long long)g_cp_sum_runs);
  printf("NPU model: %llu EW runs, %.1f M elements; driver rejects=%u\n",
         (unsigned long long)g_ew_runs, g_ew_elems / 1e6, g_npu_ew_stats.rejects);
  printf("NPU model: %llu SM rows (%u ops, %u CPU-fallback rows)\n", (unsigned long long)g_sm_rows,
         g_npu_sm_stats.ops, g_npu_sm_stats.cpu_rows);
}
