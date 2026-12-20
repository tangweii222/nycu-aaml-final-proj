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
static std::deque<int> bq;  // pending B responses (delay)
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
  dut->M_AXI_ARREADY = !stall;
  dut->M_AXI_RVALID = 0; dut->M_AXI_RLAST = 0;
  if (!rq.empty() && rq.front().delay <= 0 && (int)(rnd() % 100) >= stall_pct) {
    RBurst& b = rq.front();
    dut->M_AXI_RVALID = 1;
    dut->M_AXI_RDATA = rd32(b.addr + 4 * r_beat);
    dut->M_AXI_RLAST = (r_beat == b.beats - 1);
  }
  dut->M_AXI_AWREADY = (int)(rnd() % 100) >= stall_pct;
  dut->M_AXI_WREADY = !wq.empty() && (int)(rnd() % 100) >= stall_pct;
  dut->M_AXI_BVALID = !bq.empty() && bq.front() <= 0;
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
  uint32_t w_data = dut->M_AXI_WDATA; bool w_last = dut->M_AXI_WLAST;
  bool b_hs = dut->M_AXI_BVALID && dut->M_AXI_BREADY;

  dut->clk = 1; dut->eval();
  cyc++;

  if (ar_hs) {
    if ((ar_addr & 0xFFF) + 4 * (ar_len + 1) > 0x1000) { printf("ERROR AR crosses 4KiB %08x len %d\n", ar_addr, ar_len); errors++; }
    rq.push_back({ar_addr, ar_len + 1, (int)(rnd() % 12) + 4});
  }
  if (r_hs) {
    if (++r_beat == rq.front().beats) { rq.pop_front(); r_beat = 0; }
  }
  for (auto& b : rq) if (b.delay > 0) { b.delay--; break; }
  if (aw_hs) {
    if ((aw_addr & 0xFFF) + 4 * (aw_len + 1) > 0x1000) { printf("ERROR AW crosses 4KiB\n"); errors++; }
    wq.push_back({aw_addr, aw_len + 1});
  }
  if (w_hs) {
    if (wq.empty()) { printf("ERROR W before AW\n"); errors++; }
    else {
      wr32(wq.front().addr + 4 * w_beat, w_data);
      bool exp_last = (w_beat == wq.front().beats - 1);
      if (w_last != exp_last) { printf("ERROR WLAST mismatch\n"); errors++; }
      if (++w_beat == wq.front().beats) { wq.pop_front(); w_beat = 0; bq.push_back((int)(rnd() % 6)); }
    }
  }
  if (b_hs) bq.pop_front();
  if (!bq.empty() && bq.front() > 0) bq.front()--;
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

struct Case {
  int M, N, K, lda, ldb, ldc; int a_off, b_off, out_off, amin, amax; int32_t mult; int shift; bool bias;
};

static uint32_t alloc_ptr;
static uint32_t alloc(uint32_t bytes, uint32_t align = 32) {
  alloc_ptr = (alloc_ptr + align - 1) & ~(align - 1);
  uint32_t a = alloc_ptr; alloc_ptr += bytes; return a;
}

static bool run_case(const Case& c, const char* name, bool verbose) {
  alloc_ptr = BASE + 0x1000 + (rnd() % 64) * 32;   // random 4KiB phase
  uint32_t A = alloc(c.M * c.lda), B = alloc(c.N * c.ldb), Bi = alloc(4 * c.N);
  uint32_t C = alloc(c.M * c.ldc + 64, 8) + 0;  // rows + guard
  for (uint32_t i = A - BASE; i < alloc_ptr - BASE; ++i) mem[i] = rnd();
  for (int i = 0; i < c.N; ++i) { int32_t v = (int32_t)(rnd() % 200001) - 100000; memcpy(&mem[Bi - BASE + 4 * i], &v, 4); }
  std::vector<uint8_t> before(mem.begin() + (C - BASE), mem.begin() + (C - BASE) + c.M * c.ldc + 64);
  std::vector<int8_t> ref(c.M * c.ldc);
  memcpy(ref.data(), before.data(), ref.size());
  npu_ref_gemm((int8_t*)&mem[A - BASE], c.lda, c.a_off, (int8_t*)&mem[B - BASE], c.ldb, c.b_off,
               c.bias ? (int32_t*)&mem[Bi - BASE] : nullptr, ref.data(), c.ldc, c.M, c.N, c.K,
               c.mult, c.shift, c.out_off, c.amin, c.amax);
  op(3, 0, A, c.lda); op(3, 1, B, c.ldb); op(3, 2, C, c.ldc);
  op(3, 3, c.M | (c.N << 16), c.K);
  op(3, 4, (c.a_off & 0xFFFF) | (c.b_off << 16), (c.out_off & 0xFFFF) | ((c.amin & 0xFF) << 16) | ((c.amax & 0xFF) << 24));
  op(3, 5, c.mult, c.shift);
  op(3, 6, c.bias ? Bi : 0, 0);
  uint64_t t0 = cyc;
  op(3, 7, 0, 0);
  uint64_t cycles = cyc - t0;
  long bad = 0;
  for (int m = 0; m < c.M; ++m)
    for (int n = 0; n < c.ldc; ++n) {
      int8_t got = (int8_t)mem[C - BASE + m * c.ldc + n];
      if (got != ref[m * c.ldc + n]) { if (bad < 5) printf("  mismatch m=%d n=%d got %d exp %d\n", m, n, got, ref[m * c.ldc + n]); bad++; }
    }
  for (int g = 0; g < 64; ++g)
    if (mem[C - BASE + c.M * c.ldc + g] != before[c.M * c.ldc + g]) { bad++; printf("  guard overwritten\n"); break; }
  double macs = (double)c.M * c.N * c.K;
  if (verbose || bad)
    printf("%-26s M=%3d N=%4d K=%4d bias=%d: %s  cycles=%llu  (%.1f MAC/cycle)\n", name, c.M, c.N, c.K, c.bias,
           bad ? "FAIL" : "PASS", (unsigned long long)cycles, macs / cycles);
  return bad == 0;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  rnd_state = argc > 1 ? atoi(argv[1]) : 1;
  int ncases = argc > 2 ? atoi(argv[2]) : 200;
  dut = new VNPU;
  dut->rst_n = 0; dut->NPU_start = 0;
  for (int i = 0; i < 5; ++i) tick();
  dut->rst_n = 1; tick();

  // sanity: template example op (funct3 = 0)
  if (op(0, 5, 10, 20) != 35) { printf("ERROR example op\n"); errors++; }

  int pass = 0, fail = 0;
  for (int t = 0; t < ncases; ++t) {
    Case c;
    c.M = 1 + rnd() % 128;
    c.N = 8 * (1 + rnd() % 8);
    c.K = 4 * (1 + rnd() % (rnd() % 8 == 0 ? 512 : 64));
    c.lda = c.K + 4 * (rnd() % 3); c.ldb = c.K + 4 * (rnd() % 3); c.ldc = c.N + 8 * (rnd() % 2);
    c.a_off = (int)(rnd() % 511) - 255; c.b_off = (rnd() % 2) ? 0 : (int)(rnd() % 511) - 255;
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
    Case c{b.M, b.N, b.K, b.K, b.K, b.N, 5, 0, -3, -128, 127, 1518500250, -9, b.bias};
    if (run_case(c, b.n, true)) pass++; else fail++;
  }
  printf("\nTOTAL: %d PASS, %d FAIL, protocol errors=%ld\n", pass, fail, errors);
  delete dut;
  return (fail || errors) ? 1 : 0;
}
