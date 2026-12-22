// Verilator testbench for Platform/hw/srcs/NPU.v (GEMM engine).
// AXI4 slave memory model with randomized READY/VALID gaps and latencies;
// results are compared byte-for-byte with host_sim/npu_ref.h, and bytes
// outside C must stay untouched.
//   ./obj_dir/Vnpu [seed] [random_cases]
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <deque>
#include <vector>
#include "VNPU.h"
#include "verilated.h"
#include "../npu_ref.h"

static VNPU* dut;
static uint64_t cyc = 0;
static const uint32_t BASE = 0x60000000u;
static const uint32_t MEMSZ = 8u << 20;
static std::vector<uint8_t> mem(MEMSZ);
static uint32_t rnd_state = 1;
static uint32_t rnd() { rnd_state = rnd_state * 1103515245u + 12345u; return rnd_state >> 8; }
static int stall_pct = 30;  // % of cycles a READY/VALID is withheld

struct RBurst { uint32_t addr; int beats; int delay; };
static std::deque<RBurst> rq;
static int r_beat = 0;
struct WBurst { uint32_t addr; int beats; };
static std::deque<WBurst> wq;
static int w_beat = 0;
static std::deque<uint64_t> bq;  // pending B responses (cycle at which BVALID may rise)
// Perf mode: fixed DDR latencies (cycles from AR to first R, from WLAST to B)
// instead of the random ones; -1 = random. AXI channel activity counters.
static int rlat = -1, blat = -1;
static int maxr = 0, maxw = 0;   // > 0: outstanding read / write bursts the slave accepts (board SmartConnect: 2)
static uint64_t n_ar = 0, n_aw = 0, cyc_rbusy = 0, cyc_wbusy = 0;
static long errors = 0;

static uint32_t rd32(uint32_t a) {
  if (a < BASE || a + 4 > BASE + MEMSZ || (a & 3)) { printf("ERROR bad read addr %08x\n", a); errors++; return 0; }
  uint32_t v; memcpy(&v, &mem[a - BASE], 4); return v;
}
static void wr32(uint32_t a, uint32_t v) {
  if (a < BASE || a + 4 > BASE + MEMSZ || (a & 3)) { printf("ERROR bad write addr %08x\n", a); errors++; return; }
  memcpy(&mem[a - BASE], &v, 4);
}

static void tick() {
  // ---- drive slave outputs for this cycle (based on state) ----
  bool stall = (int)(rnd() % 100) < stall_pct;
  dut->M_AXI_ARREADY = !stall && !(maxr > 0 && (int)rq.size() >= maxr);
  dut->M_AXI_RVALID = 0; dut->M_AXI_RLAST = 0;
  if (!rq.empty() && rq.front().delay <= 0 && (int)(rnd() % 100) >= stall_pct) {
    RBurst& b = rq.front();
    dut->M_AXI_RVALID = 1;
    dut->M_AXI_RDATA = rd32(b.addr + 4 * r_beat);
    dut->M_AXI_RLAST = (r_beat == b.beats - 1);
  }
  dut->M_AXI_AWREADY = (int)(rnd() % 100) >= stall_pct &&
                       !(maxw > 0 && (int)(wq.size() + bq.size()) >= maxw);
  dut->M_AXI_WREADY = !wq.empty() && (int)(rnd() % 100) >= stall_pct;
  dut->M_AXI_BVALID = !bq.empty() && bq.front() <= cyc;   // pipelined write path
  dut->M_AXI_BRESP = 0;
  dut->M_AXI_RRESP = 0; dut->M_AXI_RID = 0;

  dut->clk = 0; dut->eval();
  // ---- sample handshakes at the rising edge ----
  bool ar_hs = dut->M_AXI_ARVALID && dut->M_AXI_ARREADY;
  uint32_t ar_addr = dut->M_AXI_ARADDR; int ar_len = dut->M_AXI_ARLEN;
  bool r_hs = dut->M_AXI_RVALID && dut->M_AXI_RREADY;
  bool aw_hs = dut->M_AXI_AWVALID && dut->M_AXI_AWREADY;
  uint32_t aw_addr = dut->M_AXI_AWADDR; int aw_len = dut->M_AXI_AWLEN;
  bool w_hs = dut->M_AXI_WVALID && dut->M_AXI_WREADY;
  uint32_t w_data = dut->M_AXI_WDATA; bool w_last = dut->M_AXI_WLAST; int w_strb = dut->M_AXI_WSTRB;
  bool b_hs = dut->M_AXI_BVALID && dut->M_AXI_BREADY;

  dut->clk = 1; dut->eval();
  cyc++;

  if (ar_hs) {
    if ((ar_addr & 0xFFF) + 4 * (ar_len + 1) > 0x1000) { printf("ERROR AR crosses 4KiB %08x len %d\n", ar_addr, ar_len); errors++; }
    rq.push_back({ar_addr, ar_len + 1, rlat >= 0 ? rlat : (int)(rnd() % 12) + 4});
    n_ar++;
  }
  if (r_hs) {
    if (++r_beat == rq.front().beats) { rq.pop_front(); r_beat = 0; }
  }
  for (auto& b : rq) if (b.delay > 0) { b.delay--; break; }
  if (aw_hs) {
    if ((aw_addr & 0xFFF) + 4 * (aw_len + 1) > 0x1000) { printf("ERROR AW crosses 4KiB\n"); errors++; }
    wq.push_back({aw_addr, aw_len + 1});
    n_aw++;
  }
  if (w_hs) {
    if (wq.empty()) { printf("ERROR W before AW\n"); errors++; }
    else {
      uint32_t wa = wq.front().addr + 4 * w_beat;
      uint32_t old = rd32(wa), m = 0;
      for (int l = 0; l < 4; ++l) if (w_strb & (1 << l)) m |= 0xFFu << (8 * l);
      wr32(wa, (old & ~m) | (w_data & m));
      bool exp_last = (w_beat == wq.front().beats - 1);
      if (w_last != exp_last) { printf("ERROR WLAST mismatch\n"); errors++; }
      if (++w_beat == wq.front().beats) { wq.pop_front(); w_beat = 0; bq.push_back(cyc + (blat >= 0 ? blat : (int)(rnd() % 6))); }
    }
  }
  if (b_hs) bq.pop_front();
  if (!rq.empty() || dut->M_AXI_ARVALID) cyc_rbusy++;
  if (!wq.empty() || !bq.empty() || dut->M_AXI_AWVALID) cyc_wbusy++;
}

static uint32_t op(int f3, int f7, uint32_t rs1, uint32_t rs2) {
  dut->funct3_i = f3; dut->funct7_i = f7; dut->rs1_i = rs1; dut->rs2_i = rs2;
  dut->NPU_start = 1; tick(); dut->NPU_start = 0;
  uint64_t t0 = cyc;
  while (!dut->NPU_done) {
    tick();
    if (cyc - t0 > 50000000ull) { printf("ERROR timeout\n"); exit(1); }
  }
  uint32_t r = dut->NPU_out;
  tick();
  return r;
}

#ifndef TB_TN
#define TB_TN 13   // NPU GEMM: B rows (output columns) per tile, must match NPU.v TN
#endif
static int rup_tn(int n) { return (n + TB_TN - 1) / TB_TN * TB_TN; }
struct Case {
  int M, N, K, lda, ldb, ldc; int a_off, b_off, out_off, amin, amax; int32_t mult; int shift; bool bias;
  int Nr = 0, ao = 0, bo = 0, co = 0;   // real N (0 = N), byte offsets of A / B / C
  int cpage = -1;                       // >= 0: C placed at this offset in a 4 KiB page
};

static uint32_t alloc_ptr;
static uint32_t alloc(uint32_t bytes, uint32_t align = 32) {
  alloc_ptr = (alloc_ptr + align - 1) & ~(align - 1);
  uint32_t a = alloc_ptr; alloc_ptr += bytes; return a;
}

static bool perf_mode = false;
static bool run_case(const Case& c, const char* name, bool verbose) {
  const int Nr = c.Nr ? c.Nr : c.N;
  alloc_ptr = BASE + 0x1000 + (rnd() % 64) * 32;   // random 4KiB phase
  uint32_t A = alloc(c.M * c.lda + 8, 4) + c.ao, B = alloc(c.N * c.ldb + 8, 4) + c.bo, Bi = alloc(4 * c.N);
  uint32_t C0 = alloc(c.M * c.ldc + 64 + 8 + (c.cpage >= 0 ? 4096 : 0), 4);   // 4 guard bytes + rows + guard
  if (c.cpage >= 0) C0 += ((uint32_t)c.cpage - (C0 + 4 + c.co)) & 0xFFF;
  uint32_t C = C0 + 4 + c.co;
  const uint32_t clen = c.M * c.ldc + 64 + 8;
  for (uint32_t i = A - BASE - c.ao; i < alloc_ptr - BASE; ++i) mem[i] = rnd();
  for (int i = 0; i < c.N; ++i) { int32_t v = (int32_t)(rnd() % 200001) - 100000; memcpy(&mem[Bi - BASE + 4 * i], &v, 4); }
  std::vector<uint8_t> before(mem.begin() + (C0 - BASE), mem.begin() + (C0 - BASE) + clen);
  std::vector<uint8_t> ref(before);
  npu_ref_gemm((int8_t*)&mem[A - BASE], c.lda, c.a_off, (int8_t*)&mem[B - BASE], c.ldb, c.b_off,
               c.bias ? (int32_t*)&mem[Bi - BASE] : nullptr, (int8_t*)ref.data() + (C - C0), c.ldc, c.M, Nr, c.K,
               c.mult, c.shift, c.out_off, c.amin, c.amax);
  op(3, 0, A, c.lda); op(3, 1, B, c.ldb); op(3, 2, C, c.ldc);
  op(3, 3, c.M | (c.N << 16), c.K | ((Nr == c.N ? 0 : Nr) << 16));
  op(3, 4, (c.a_off & 0xFFFF) | (c.b_off << 16), (c.out_off & 0xFFFF) | ((c.amin & 0xFF) << 16) | ((c.amax & 0xFF) << 24));
  op(3, 5, c.mult, c.shift);
  op(3, 6, c.bias ? Bi : 0, 0);
  uint64_t t0 = cyc;
  const uint64_t ar0 = n_ar, aw0 = n_aw, rb0 = cyc_rbusy, wb0 = cyc_wbusy;
  op(3, 7, 0, 0);
  uint64_t cycles = cyc - t0;
  if (perf_mode)
    printf("perf %-10s cycles=%llu AR=%llu AW=%llu rbusy=%.0f%% wbusy=%.0f%%\n", name,
           (unsigned long long)cycles, (unsigned long long)(n_ar - ar0), (unsigned long long)(n_aw - aw0),
           100.0 * (cyc_rbusy - rb0) / cycles, 100.0 * (cyc_wbusy - wb0) / cycles);
  long bad = 0;
  for (uint32_t i = 0; i < clen; ++i) {
    uint8_t got = mem[C0 - BASE + i];
    if (got != ref[i]) {
      if (bad < 5) printf("  mismatch at C%+d got %d exp %d (before %d)\n", (int)i - (int)(C - C0), (int8_t)got, (int8_t)ref[i], (int8_t)before[i]);
      bad++;
    }
  }
  double macs = (double)c.M * Nr * c.K;
  if (verbose || bad)
    printf("%-26s M=%3d N=%4d(%4d) K=%4d lda=%d ldb=%d ldc=%d off=%d/%d/%d bias=%d: %s  cycles=%llu  (%.1f MAC/cycle)\n", name, c.M, Nr, c.N, c.K,
           c.lda, c.ldb, c.ldc, c.ao, c.bo, c.co, c.bias, bad ? "FAIL" : "PASS", (unsigned long long)cycles, macs / cycles);
  return bad == 0;
}

// ---------------------------------------------------------------------------
// Element-wise engine (funct3 = 4)
// ---------------------------------------------------------------------------
struct EwCase {
  int op, ma, mb, cols, rows;     // modes: 0 FULL, 1 COL, 2 ROW, 3 SCALAR
  int32_t mult; int shift; int ooff, amin, amax;
  int tab_kind;                   // 0: add-like (big values), 1: mul (offsets)
};

static int32_t ew_raw(int op, int32_t x, int32_t y) {
  uint32_t ux = (uint32_t)x, uy = (uint32_t)y;
  switch (op) {
    case 0: return (int32_t)(ux + uy);
    case 1: return (int32_t)(ux - uy);
    case 2: return (int32_t)(ux * uy);
    default: { uint32_t d = ux - uy; return (int32_t)(d * d); }
  }
}

static bool run_ew_case(const EwCase& c, const char* name, bool verbose) {
  const int N = c.rows * c.cols;
  alloc_ptr = BASE + 0x1000 + (rnd() % 128) * 32;
  auto len_of = [&](int m) { return m == 0 ? N : m == 1 ? c.cols : m == 2 ? c.rows : 1; };
  const int la = len_of(c.ma), lb = len_of(c.mb);
  uint32_t A = alloc(la + 8, 4) + (c.ma ? rnd() % 4 : 0);
  uint32_t B = alloc(lb + 8, 4) + (c.mb ? rnd() % 4 : 0);
  uint32_t T = alloc(2048, 4);
  uint32_t C = alloc(N + 64, 4);
  for (uint32_t i = A - BASE - (A & 3); i < alloc_ptr - BASE; ++i) mem[i] = rnd();
  int32_t t1[256], t2[256];
  for (int v = 0; v < 256; ++v) {
    if (c.tab_kind == 1) { t1[v] = (v - 128) + (int)(c.mult & 0xFF) - 128; t2[v] = (v - 128) - 7; }
    else if (c.op == 3) { t1[v] = (int32_t)(rnd() % 65536) - 32768; t2[v] = (int32_t)(rnd() % 65536) - 32768; }
    else { t1[v] = (int32_t)(rnd() % (1u << 29)) - (1 << 28); t2[v] = (int32_t)(rnd() % (1u << 29)) - (1 << 28); }
  }
  memcpy(&mem[T - BASE], t1, 1024); memcpy(&mem[T - BASE + 1024], t2, 1024);
  std::vector<uint8_t> before(mem.begin() + (C - BASE), mem.begin() + (C - BASE) + N + 64);
  std::vector<int8_t> ref(N);
  for (int i = 0; i < N; ++i) {
    int col = i % c.cols, row = i / c.cols;
    auto idx = [&](int m) { return m == 0 ? i : m == 1 ? col : m == 2 ? row : 0; };
    int8_t a = (int8_t)mem[A - BASE + idx(c.ma)], b = (int8_t)mem[B - BASE + idx(c.mb)];
    int32_t raw = ew_raw(c.op, t1[a + 128], t2[b + 128]);
    int32_t v = npu_ref_requant(raw, c.mult, c.shift) + c.ooff;
    v = v < c.amin ? c.amin : v; v = v > c.amax ? c.amax : v;
    ref[i] = (int8_t)v;
  }
  op(4, 0, A, B); op(4, 1, C, N);
  op(4, 2, c.cols | (c.op << 16) | (c.ma << 18) | (c.mb << 20), T);
  op(4, 3, c.mult, c.shift);
  op(4, 4, 0, (c.ooff & 0xFFFF) | ((c.amin & 0xFF) << 16) | ((c.amax & 0xFF) << 24));
  op(4, 5, c.ma ? la : 0, c.mb ? lb : 0);
  uint64_t t0 = cyc;
  op(4, 7, 0, 0);
  uint64_t cycles = cyc - t0;
  long bad = 0;
  for (int i = 0; i < N; ++i) {
    int8_t got = (int8_t)mem[C - BASE + i];
    if (got != ref[i]) { if (bad < 5) printf("  mismatch i=%d got %d exp %d\n", i, got, ref[i]); bad++; }
  }
  for (int g = 0; g < 64; ++g)
    if (mem[C - BASE + N + g] != before[N + g]) { bad++; printf("  guard overwritten\n"); break; }
  if (verbose || bad)
    printf("%-30s op=%d ma=%d mb=%d %dx%d: %s  cycles=%llu (%.2f cycles/elem)\n", name, c.op, c.ma, c.mb,
           c.rows, c.cols, bad ? "FAIL" : "PASS", (unsigned long long)cycles, (double)cycles / N);
  return bad == 0;
}

// ---- strided copy engine (funct3 = 6) ----
// read: rows_r rows of lr bytes at pitch pr from src; write: rows_w rows of lw
// bytes at pitch pw to dst; lr * rows_r == lw * rows_w.
static bool cp_run(uint32_t src, uint32_t dst, int lr, int rr, int pr, int lw, int rw, int pw,
                   const char* name, bool verbose) {
  std::vector<uint8_t> stream;
  for (int i = 0; i < rr; ++i)
    for (int b = 0; b < lr; ++b) stream.push_back(mem[src - BASE + (uint32_t)i * pr + b]);
  std::vector<uint8_t> gold(mem);
  size_t k = 0;
  for (int j = 0; j < rw; ++j)
    for (int b = 0; b < lw; ++b) gold[dst - BASE + (uint32_t)j * pw + b] = stream[k++];
  long e0 = errors;
  op(6, 0, src, dst);
  op(6, 1, lr, rr);
  op(6, 2, lw, rw);
  op(6, 3, pr, pw);
  uint64_t a0 = n_ar, w0 = n_aw, t0 = cyc;
  op(6, 7, 0, 0);
  uint64_t dt = cyc - t0;
  bool ok = (mem == gold) && errors == e0;
  if (verbose)
    printf("%s %-26s bytes=%d cycles=%llu (%.2f B/cyc) AR=%llu AW=%llu %s\n",
           perf_mode ? "perf" : "  ", name, lr * rr, (unsigned long long)dt,
           (double)lr * rr / dt, (unsigned long long)(n_ar - a0),
           (unsigned long long)(n_aw - w0), ok ? "PASS" : "FAIL");
  if (!ok && !verbose && !perf_mode) {
    size_t bad = 0;
    while (bad < mem.size() && mem[bad] == gold[bad]) ++bad;
    printf("  %s FAIL lr=%d rr=%d pr=%d lw=%d rw=%d pw=%d src=%08x dst=%08x first diff at %08x\n",
           name, lr, rr, pr, lw, rw, pw, src, dst, (unsigned)(BASE + bad));
  }
  return ok;
}
static bool run_cp_random(int t) {
  int lrw, rr, lww, rw;
  do {
    lrw = 1 + rnd() % (rnd() % 4 == 0 ? 1500 : 40);
    rr = 1 + rnd() % (rnd() % 4 == 0 ? 300 : 20);
  } while (lrw * rr > 60000);
  const int T = lrw * rr;                     // words
  std::vector<int> div;
  for (int d = 1; d <= T; ++d) if (T % d == 0) div.push_back(d);
  lww = div[rnd() % div.size()]; rw = T / lww;
  const int pr = 4 * (lrw + (rnd() % 3 ? (int)(rnd() % 40) : 0));
  const int pw = 4 * (lww + (rnd() % 3 ? (int)(rnd() % 40) : 0));
  const uint32_t sbytes = (uint32_t)pr * (rr - 1) + 4 * lrw;
  const uint32_t dbytes = (uint32_t)pw * (rw - 1) + 4 * lww;
  alloc_ptr = BASE + 0x10000 + 4 * (rnd() % 1024);
  uint32_t src = alloc(sbytes, 4);
  uint32_t dst = alloc(dbytes + 4 * (rnd() % 1024) + 16, 4) + 4 * (rnd() % 4);
  // a draw whose buffers do not fit the memory model: draw again
  if ((uint64_t)(dst - BASE) + dbytes + 64 > mem.size()) return run_cp_random(t);
  for (uint32_t i = src - BASE; i < dst - BASE + dbytes + 64; ++i) mem[i] = rnd();
  char nm[32]; snprintf(nm, sizeof nm, "cp random#%d", t);
  return cp_run(src, dst, 4 * lrw, rr, pr, 4 * lww, rw, pw, nm, false);
}
// RUN_SUM (funct7 6): rr rows of lr bytes at pitch pr from src -> rr int32 row
// sums (signed bytes) written contiguously at dst.
static bool cp_sum_run(uint32_t src, int lr, int rr, int pr, uint32_t dst, const char* name,
                       bool verbose) {
  std::vector<uint8_t> gold(mem);
  for (int i = 0; i < rr; ++i) {
    int32_t s = 0;
    for (int b = 0; b < lr; ++b) s += (int8_t)mem[src - BASE + (uint32_t)i * pr + b];
    memcpy(&gold[dst - BASE + 4u * i], &s, 4);
  }
  long e0 = errors;
  op(6, 0, src, dst);
  op(6, 1, lr, rr);
  op(6, 2, 4 * rr, 1);
  op(6, 3, pr, 4 * rr);
  uint64_t a0 = n_ar, w0 = n_aw, t0 = cyc;
  op(6, 6, 0, 0);
  uint64_t dt = cyc - t0;
  bool ok = (mem == gold) && errors == e0;
  if (verbose)
    printf("%s %-26s bytes=%d cycles=%llu (%.2f B/cyc) AR=%llu AW=%llu %s\n",
           perf_mode ? "perf" : "  ", name, lr * rr, (unsigned long long)dt,
           (double)lr * rr / dt, (unsigned long long)(n_ar - a0),
           (unsigned long long)(n_aw - w0), ok ? "PASS" : "FAIL");
  if (!ok && !verbose) {
    size_t bad = 0;
    while (bad < mem.size() && mem[bad] == gold[bad]) ++bad;
    printf("  %s FAIL lr=%d rr=%d pr=%d src=%08x dst=%08x first diff at %08x\n", name, lr, rr,
           pr, src, dst, (unsigned)(BASE + bad));
  }
  return ok;
}
static bool run_cp_sum_random(int t) {
  int lrw, rr;
  do {
    lrw = 1 + rnd() % (rnd() % 4 == 0 ? 600 : 40);
    rr = 1 + rnd() % (rnd() % 3 == 0 ? 1200 : 20);
  } while (lrw * rr > 60000);
  const int pr = 4 * (lrw + (rnd() % 3 ? (int)(rnd() % 40) : 0));
  alloc_ptr = BASE + 0x10000 + 4 * (rnd() % 1024);
  uint32_t src = alloc((uint32_t)pr * (rr - 1) + 4 * lrw, 4);
  uint32_t dst = alloc(4 * rr + 64, 4) + 4 * (rnd() % 4);
  for (uint32_t i = src - BASE; i < dst - BASE + 4 * rr + 64; ++i) mem[i] = rnd();
  char nm[32]; snprintf(nm, sizeof nm, "cp sum random#%d", t);
  bool ok = cp_sum_run(src, 4 * lrw, rr, pr, dst, nm, false);
  // a plain copy right after must not be affected by the sum mode
  ok &= run_cp_random(t + 100000);
  return ok;
}
// BERT data movement: head split / merge of [125,8,64] and a 64000-byte RESHAPE
static bool run_cp_bert(bool verbose) {
  bool ok = true;
  alloc_ptr = BASE + 0x40000;
  uint32_t a = alloc(64000, 16), b = alloc(64000, 16);
  for (uint32_t i = a - BASE; i < a - BASE + 64000; ++i) mem[i] = rnd();
  uint64_t t0 = cyc;
  for (int h = 0; h < 8; ++h)  // [125,8,64] -> [8,125,64]
    ok &= cp_run(a + 64 * h, b + 8000 * h, 64, 125, 512, 8000, 1, 8000, "CP head split (1 head)", verbose && h == 0);
  uint64_t t_split = cyc - t0; t0 = cyc;
  for (int h = 0; h < 8; ++h)  // [8,125,64] -> [125,8,64]
    ok &= cp_run(b + 8000 * h, a + 64 * h, 8000, 1, 8000, 64, 125, 512, "CP head merge (1 head)", verbose && h == 0);
  uint64_t t_merge = cyc - t0;
  ok &= cp_run(a, b, 64000, 1, 64000, 64000, 1, 64000, "CP reshape 64000", verbose);
  // MEAN over the hidden axis: 125 rows x 512, and the [CLS]-only single row
  uint32_t sums = alloc(512, 16);
  ok &= cp_sum_run(a, 512, 125, 512, sums, "CP row sum 125x512", verbose);
  ok &= cp_sum_run(a, 512, 1, 64000, sums, "CP row sum 1x512", verbose);
  if (verbose || perf_mode)
    printf("%s CP transpose 8 heads incl. config: split=%llu merge=%llu cycles\n",
           perf_mode ? "perf" : "  ", (unsigned long long)t_split, (unsigned long long)t_merge);
  return ok;
}

// ---- softmax row engine (funct3 = 5) ----
static int32_t sm_acc[256], sm_exp[256];
static void sm_tables(int kind) {
  for (int d = 0; d < 256; ++d) {
    if (kind == 0) {  // random within the documented ranges
      sm_acc[d] = (int32_t)(rnd() % ((1u << 19) + 1));
      sm_exp[d] = (int32_t)(((uint32_t)rnd() << 8 ^ rnd()) & 0x7FFFFFFFu);
    } else {          // monotone, like exp(-d * k), zero tail
      double e = 2147483647.0 * __builtin_exp(-0.04 * d * kind);
      sm_exp[d] = (d > 200) ? 0 : (int32_t)e;
      sm_acc[d] = (int32_t)((sm_exp[d] + (1 << 11)) >> 12);
    }
  }
}
static bool sm_load(uint32_t T) {
  memcpy(&mem[T - BASE], sm_acc, 1024); memcpy(&mem[T - BASE + 1024], sm_exp, 1024);
  op(5, 0, T, 0);
  return true;
}
// one row: returns false on mismatch. in/out addresses arbitrary.
static bool sm_row(uint32_t in, uint32_t out, int D, uint32_t sc, int shift, uint64_t* cyc_out) {
  int mx = -128;
  for (int i = 0; i < D; ++i) { int v = (int8_t)mem[in - BASE + i]; if (v > mx) mx = v; }
  uint32_t sum = 0;
  for (int i = 0; i < D; ++i) sum += (uint32_t)sm_acc[(mx - (int8_t)mem[in - BASE + i]) & 255];
  std::vector<int8_t> ref(D);
  for (int i = 0; i < D; ++i) {
    int d = (mx - (int8_t)mem[in - BASE + i]) & 255;
    uint64_t p = (uint64_t)(uint32_t)sm_exp[d] * sc;
    uint32_t h = (uint32_t)((p + (1ull << 30)) >> 31);
    uint32_t mask = (shift ? ((1u << shift) - 1) : 0);
    uint32_t u = (h >> shift) + (((h & mask) > (mask >> 1)) ? 1 : 0);
    int y = (int)u - 128; if (y > 127) y = 127;
    ref[i] = (int8_t)y;
  }
  uint64_t t0 = cyc;
  uint32_t got_sum = op(5, 1, in, D);
  op(5, 2, shift, 0);
  op(5, 3, out, sc);
  if (cyc_out) *cyc_out += cyc - t0;
  bool ok = (got_sum == sum);
  if (!ok) {
    printf("  sum mismatch got %u exp %u (D=%d in%%4=%d mx=%d)\n", got_sum, sum, D, in & 3, mx);
    for (int m = -128; m < 128; ++m) {
      uint32_t s2 = 0;
      for (int i = 0; i < D; ++i) s2 += (uint32_t)sm_acc[(m - (int8_t)mem[in - BASE + i]) & 255];
      if (s2 == got_sum) printf("   -> matches max=%d\n", m);
    }
    uint32_t pre = 0;
    for (int i = 0; i < D; ++i) {
      pre += (uint32_t)sm_acc[(mx - (int8_t)mem[in - BASE + i]) & 255];
      if (pre == got_sum) printf("   -> matches prefix of %d elems\n", i + 1);
      if (sum - pre == got_sum) printf("   -> matches suffix after %d elems\n", i + 1);
    }
  }
  for (int i = 0; i < D; ++i)
    if ((int8_t)mem[out - BASE + i] != ref[i]) {
      if (ok) printf("  out mismatch i=%d got %d exp %d (D=%d in%%4=%d out%%4=%d)\n", i,
                     (int8_t)mem[out - BASE + i], ref[i], D, in & 3, out & 3);
      ok = false;
    }
  return ok;
}
static bool run_sm_random(int t) {
  alloc_ptr = BASE + 0x2000 + (rnd() % 256) * 32;
  int D = 1 + rnd() % (rnd() % 3 == 0 ? 1020 : 130);
  uint32_t T = alloc(2048, 4);
  sm_tables(rnd() % 2 ? 0 : 1 + rnd() % 3);
  sm_load(T);
  uint32_t in = alloc(D + 8, 4) + rnd() % 4;
  uint32_t out = alloc(D + 16, 4) + 4 + rnd() % 4;
  for (uint32_t i = in - BASE - 4; i < alloc_ptr - BASE + 8; ++i) mem[i] = rnd();
  if (rnd() % 4 == 0) for (int i = 0; i < D; ++i) mem[in - BASE + i] = 0x80 + rnd() % 3;  // ties / min
  std::vector<uint8_t> g0(mem.begin() + (out - BASE - 4), mem.begin() + (out - BASE));
  std::vector<uint8_t> g1(mem.begin() + (out - BASE + D), mem.begin() + (out - BASE + D + 8));
  uint32_t sc = ((uint32_t)rnd() << 8 ^ rnd()) & 0x7FFFFFFFu;
  int shift = (rnd() % 4 == 0) ? (int)(rnd() % 32) : 23 + (int)(rnd() % 7);
  bool ok = sm_row(in, out, D, sc, shift, nullptr);
  if (!std::equal(g0.begin(), g0.end(), mem.begin() + (out - BASE - 4)) ||
      !std::equal(g1.begin(), g1.end(), mem.begin() + (out - BASE + D))) {
    printf("  guard bytes overwritten (D=%d out%%4=%d)\n", D, out & 3); ok = false;
  }
  if (!ok) printf("sm random#%d FAIL\n", t);
  return ok;
}
// contiguous rows x D (rows share words): every row in place order, like the model
static bool run_sm_rows(const char* name, int rows, int D, bool verbose) {
  alloc_ptr = BASE + 0x2000;
  uint32_t T = alloc(2048, 4);
  sm_tables(2);
  sm_load(T);
  uint32_t in = alloc(rows * D + 8, 16), out = alloc(rows * D + 8, 16);
  for (int i = 0; i < rows * D; ++i) mem[in - BASE + i] = (uint8_t)(rnd() % 64) - 32;
  uint8_t tail = mem[out - BASE + rows * D];
  uint64_t c = 0; bool ok = true;
  for (int r = 0; r < rows && ok; ++r) {
    uint32_t sc = 0x40000000u + rnd() % 0x3FFFFFFFu;
    ok = sm_row(in + r * D, out + r * D, D, sc, 23 + rnd() % 7, &c);
  }
  if (mem[out - BASE + rows * D] != tail) { printf("  tail overwritten\n"); ok = false; }
  if (verbose || !ok)
    printf("%-30s %dx%d: %s  cycles=%llu (%.1f cycles/row, %.2f cycles/elem)\n", name, rows, D,
           ok ? "PASS" : "FAIL", (unsigned long long)c, (double)c / rows, (double)c / (rows * D));
  return ok;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  rnd_state = argc > 1 ? atoi(argv[1]) : 1;
  int ncases = argc > 2 ? atoi(argv[2]) : 200;
  dut = new VNPU;
  dut->rst_n = 0; dut->NPU_start = 0;
  for (int i = 0; i < 5; ++i) tick();
  dut->rst_n = 1;
  for (int i = 0; i < 4; ++i) tick();   // the NPU re-times its reset (2-cycle release)

  // Optional fixed DDR latencies (all modes): NPU_RLAT / NPU_BLAT cycles.
  if (getenv("NPU_RLAT")) rlat = atoi(getenv("NPU_RLAT"));
  if (getenv("NPU_BLAT")) blat = atoi(getenv("NPU_BLAT"));
  if (getenv("NPU_MAXR")) maxr = atoi(getenv("NPU_MAXR"));
  if (getenv("NPU_MAXW")) maxw = atoi(getenv("NPU_MAXW"));
  if (argc > 3 && strcmp(argv[3], "perf") == 0) {
    // Perf mode: the shapes of the on-board microbench (npu_gemm_microbench),
    // no stalls, fixed latencies from NPU_RLAT / NPU_BLAT.
    perf_mode = true; stall_pct = 0;
    struct { const char* n; int M, N, K, ldc; } sh[] = {
        {"qk_direct", 125, 125, 64, 125}, {"qk_alignC", 125, 128, 64, 128},
        {"k256", 125, 128, 256, 128},     {"k1024", 125, 128, 1024, 128},
        {"m32", 32, 128, 64, 128},        {"m8", 8, 128, 64, 128},
        {"n512", 125, 512, 64, 512},      {"n8", 125, 8, 64, 8},
        {"fc512", 125, 512, 512, 512},
    };
    bool ok = run_cp_bert(true);
    for (auto& x : sh) {
      const int Np = rup_tn(x.N);
      Case c{x.M, Np, x.K, x.K, x.K, x.ldc, 3, -2, -3, -128, 127, 1518500250, -9, false};
      c.Nr = x.N;
      ok &= run_case(c, x.n, false);
    }
    printf("perf rlat=%d blat=%d %s errors=%ld\n", rlat, blat, ok ? "PASS" : "FAIL", errors);
    return ok && errors == 0 ? 0 : 1;
  }
  // sanity: template example op (funct3 = 0)
  if (op(0, 5, 10, 20) != 35) { printf("ERROR example op\n"); errors++; }

  int pass = 0, fail = 0;
  for (int t = 0; t < ncases; ++t) {
    Case c;
    c.M = 1 + rnd() % 128;
    c.N = TB_TN * (1 + rnd() % 8);
    const bool aligned = rnd() % 3 == 0;   // the old (aligned) shapes too
    if (aligned) {
      c.K = 4 * (1 + rnd() % (rnd() % 8 == 0 ? 512 : 64));
      c.lda = c.K + 4 * (rnd() % 3); c.ldb = c.K + 4 * (rnd() % 3); c.ldc = c.N + 8 * (rnd() % 2);
      c.Nr = 0; c.ao = c.bo = c.co = 0;
    } else {
      c.K = 1 + rnd() % (rnd() % 8 == 0 ? 2048 : 200);
      c.lda = c.K + rnd() % 9; c.ldb = c.K + rnd() % 9;
      c.Nr = c.N - rnd() % TB_TN;
      c.ldc = c.Nr + rnd() % 9;
      c.ao = rnd() % 4; c.bo = rnd() % 4; c.co = rnd() % 4;
    }
    // K % 4 != 0: the hardware pads with -a_off, which must fit in int8
    c.a_off = (c.K & 3) ? (int)(rnd() % 256) - 127 : (int)(rnd() % 511) - 255;
    c.b_off = (rnd() % 2) ? 0 : (int)(rnd() % 511) - 255;
    c.out_off = (int)(rnd() % 256) - 128;
    c.amin = -128 + (rnd() % 4 == 0 ? (int)(rnd() % 64) : 0);
    c.amax = 127 - (rnd() % 4 == 0 ? (int)(rnd() % 64) : 0);
    c.mult = (int32_t)(0x40000000u + (rnd() % 0x3FFFFFFFu));
    c.shift = (int)(rnd() % 20) - 16; if (rnd() % 8 == 0) c.shift = (int)(rnd() % 4);
    c.bias = rnd() % 2;
    char nm[32]; snprintf(nm, sizeof nm, "random#%d", t);
    if (run_case(c, nm, false)) pass++; else fail++;
  }
  printf("random cases: %d PASS, %d FAIL\n", pass, fail);

  // BERT-Medium shapes (seq 125), realistic quant params; cycle counts at 0% stall
  stall_pct = 0;
  struct { const char* n; int M, N, K; bool bias; } bert[] = {
      {"FC  QKV/O 125x512x512", 125, 512, 512, true},
      {"FC  FFN1 125x2048x512", 125, 2048, 512, true},
      {"FC  FFN2 125x512x2048", 125, 512, 2048, true},
      {"BMM QK^T 125x128x64", 125, 128, 64, false},
      {"BMM PV   125x64x128", 125, 64, 128, false},
  };
  for (auto& b : bert) {
    Case c{b.M, rup_tn(b.N), b.K, b.K, b.K, b.N, 5, 0, -3, -128, 127, 1518500250, -9, b.bias};
    c.Nr = b.N;
    if (run_case(c, b.n, true)) pass++; else fail++;
  }
  {  // attention shapes as the model has them: no padding copies
    Case qk{125, rup_tn(125), 64, 64, 64, 125, 5, 3, -3, -128, 127, 1518500250, -9, false};
    qk.Nr = 125;                                  // C rows of 125 bytes (unaligned)
    if (run_case(qk, "BMM QK^T 125x125x64 direct", true)) pass++; else fail++;
    Case pv{125, rup_tn(64), 125, 125, 125, 64, 5, 3, -3, -128, 127, 1518500250, -9, false};
    pv.Nr = 64;
    pv.ao = 1; pv.bo = 2;                         // K = 125, rows at any byte
    if (run_case(pv, "BMM PV 125x64x125 direct", true)) pass++; else fail++;
    // C row segments straddling a 4 KiB page: every row shifts by one byte
    for (int cp = 4086; cp < 4096; ++cp)
      for (int nr = rup_tn(16) - TB_TN + 1; nr <= 16; nr += 3) {
        Case x{24, rup_tn(16), 33, 35, 33, 4095, 7, -2, 1, -128, 127, 1518500250, -7, true};
        x.Nr = nr; x.ao = 3; x.bo = 1; x.cpage = cp;
        if (run_case(x, "C across 4 KiB", false)) pass++; else fail++;
      }
    printf("4 KiB split cases done\n");
  }
  // ---- element-wise engine ----
  stall_pct = 30;
  int ew_pass = 0, ew_fail = 0;
  for (int t = 0; t < ncases; ++t) {
    EwCase c;
    c.op = rnd() % 4; c.ma = rnd() % 4; c.mb = rnd() % 4;
    do {
      c.cols = 1 + rnd() % (rnd() % 4 == 0 ? 2044 : 200);
      c.rows = 1 + rnd() % (rnd() % 4 == 0 ? 2044 : 64);
    } while ((c.rows * c.cols) % 4 != 0 || c.rows * c.cols > 300000);
    c.tab_kind = (c.op == 2) ? 1 : 0;
    c.mult = (int32_t)(0x40000000u + (rnd() % 0x3FFFFFFFu));
    c.shift = (c.op == 2) ? (int)(rnd() % 12) - 10 : -(int)(rnd() % 31);
    if (c.op == 3) c.shift = -(int)(rnd() % 20);
    c.ooff = (int)(rnd() % 256) - 128;
    c.amin = -128 + (rnd() % 4 == 0 ? (int)(rnd() % 64) : 0);
    c.amax = 127 - (rnd() % 4 == 0 ? (int)(rnd() % 64) : 0);
    char nm[32]; snprintf(nm, sizeof nm, "ew random#%d", t);
    if (run_ew_case(c, nm, false)) ew_pass++; else ew_fail++;
  }
  printf("ew random cases: %d PASS, %d FAIL\n", ew_pass, ew_fail);
  stall_pct = 0;
  struct { const char* n; int op, ma, mb, rows, cols; } ews[] = {
      {"EW ADD full+full 125x512", 0, 0, 0, 125, 512},
      {"EW SUB col-full 125x512", 1, 1, 0, 125, 512},
      {"EW MUL row*full 125x512", 2, 2, 0, 125, 512},
      {"EW MUL row*col  125x512", 2, 2, 1, 125, 512},
      {"EW ADD mask 1000x125", 0, 0, 1, 1000, 125},
      {"EW MUL scalar 1000x125", 2, 0, 3, 1000, 125},
      {"EW SQD full-row 125x512", 3, 0, 2, 125, 512},
  };
  for (auto& e : ews) {
    EwCase c{e.op, e.ma, e.mb, e.cols, e.rows, 1518500250, e.op == 2 ? -7 : -20, -3, -128, 127, e.op == 2};
    if (run_ew_case(c, e.n, true)) ew_pass++; else ew_fail++;
  }
  pass += ew_pass; fail += ew_fail;
  // ---- softmax row engine ----
  stall_pct = 30;
  int sm_pass = 0, sm_fail = 0;
  for (int t = 0; t < ncases; ++t) { if (run_sm_random(t)) sm_pass++; else sm_fail++; }
  if (run_sm_rows("SM rows 30% stall", 40, 125, true)) sm_pass++; else sm_fail++;
  {  // edge lengths x every input / output byte offset
    const int Ds[] = {1, 2, 3, 4, 5, 124, 125, 1017, 1018, 1019, 1020};
    int ep = 0, ef = 0;
    for (int D : Ds)
      for (int io = 0; io < 4; ++io)
        for (int oo = 0; oo < 4; ++oo) {
          alloc_ptr = BASE + 0x3000;
          uint32_t T = alloc(2048, 4);
          sm_tables(0); sm_load(T);
          uint32_t in = alloc(D + 8, 4) + io, out = alloc(D + 16, 4) + 4 + oo;
          for (uint32_t i = in - BASE - io; i < alloc_ptr - BASE + 8; ++i) mem[i] = rnd();
          std::vector<uint8_t> g(mem.begin() + (out - BASE - 4), mem.begin() + (out - BASE + D + 8));
          bool ok = sm_row(in, out, D, ((uint32_t)rnd() << 8 ^ rnd()) & 0x7FFFFFFFu, 23 + rnd() % 7, nullptr);
          for (int k = 0; k < 4; ++k) if (mem[out - BASE - 4 + k] != g[k]) ok = false;
          for (int k = 0; k < 8; ++k) if (mem[out - BASE + D + k] != g[4 + D + k]) ok = false;
          if (ok) ep++; else { ef++; printf("  edge D=%d io=%d oo=%d FAIL\n", D, io, oo); }
        }
    printf("sm edge cases: %d PASS, %d FAIL\n", ep, ef);
    sm_pass += ep; sm_fail += ef;
  }
  printf("sm random cases: %d PASS, %d FAIL\n", sm_pass, sm_fail);
  stall_pct = 0;
  if (run_sm_rows("SM BERT 1000x125", 1000, 125, true)) sm_pass++; else sm_fail++;
  if (run_sm_rows("SM 8x1020", 8, 1020, true)) sm_pass++; else sm_fail++;
  pass += sm_pass; fail += sm_fail;
  // ---- strided copy engine ----
  stall_pct = 30;
  int cp_pass = 0, cp_fail = 0;
  for (int t = 0; t < ncases; ++t) { if (run_cp_random(t)) cp_pass++; else cp_fail++; }
  printf("cp random cases: %d PASS, %d FAIL\n", cp_pass, cp_fail);
  int cs_pass = 0, cs_fail = 0;
  for (int t = 0; t < ncases; ++t) { if (run_cp_sum_random(t)) cs_pass++; else cs_fail++; }
  printf("cp sum random cases (+ copy after): %d PASS, %d FAIL\n", cs_pass, cs_fail);
  cp_pass += cs_pass; cp_fail += cs_fail;
  if (run_cp_bert(true)) cp_pass++; else cp_fail++;
  stall_pct = 0;
  if (run_cp_bert(true)) cp_pass++; else cp_fail++;
  pass += cp_pass; fail += cp_fail;
  printf("\nTOTAL: %d PASS, %d FAIL, protocol errors=%ld\n", pass, fail, errors);
  delete dut;
  return (fail || errors) ? 1 : 0;
}
