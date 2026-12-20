#include "op_profiler.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "npu_gemm.h"
#include "perf.h"

namespace {
constexpr int kMaxTags = 24;
struct Entry { const char* tag; uint64_t cycles; uint32_t calls; };

class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override {
    tag_ = tag;
    t0_ = perf_get_mcycle64();
    return 0;
  }
  void EndEvent(uint32_t) override {
    uint64_t dt = perf_get_mcycle64() - t0_;
    for (int i = 0; i < n_; ++i)
      if (e_[i].tag == tag_ || strcmp(e_[i].tag, tag_) == 0) { e_[i].cycles += dt; e_[i].calls++; return; }
    if (n_ < kMaxTags) e_[n_++] = {tag_, dt, 1};
  }
  void Reset() { n_ = 0; }
  void Print() {
    uint64_t tot = 0;
    for (int i = 0; i < n_; ++i) tot += e_[i].cycles;
    printf("\n---- per-op cycles (all samples) ----\n");
    for (int i = 0; i < n_; ++i) {
      unsigned pm = tot ? (unsigned)(e_[i].cycles * 1000 / tot) : 0;
      printf("%-20s calls=%-5u cycles=", e_[i].tag, (unsigned)e_[i].calls);
      perf_print_cycles(e_[i].cycles);
      printf("  %u.%u%%\n", pm / 10, pm % 10);
    }
    printf("NPU GEMM calls=%u fallbacks=%u\n", (unsigned)g_npu_gemm_stats.calls,
           (unsigned)g_npu_gemm_stats.fallbacks);
  }
 private:
  const char* tag_ = "";
  uint64_t t0_ = 0;
  Entry e_[kMaxTags];
  int n_ = 0;
};
OpProfiler g_prof;
}  // namespace

tflite::MicroProfilerInterface* op_profiler_get() { return &g_prof; }
void op_profiler_reset() { g_prof.Reset(); }
void op_profiler_print() { g_prof.Print(); }
