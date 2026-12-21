#include "op_profiler.h"

#include <stdio.h>
#include <string.h>

#include "cls_skip.h"
#include "npu_gemm.h"
#include "perf.h"

uint32_t OpProfiler::BeginEvent(const char* tag) {
  tag_ = tag;
  t0_ = perf_get_mcycle64();
  return 0;
}

void OpProfiler::EndEvent(uint32_t) {
  uint64_t dt = perf_get_mcycle64() - t0_;
  // One event per op, in execution order (MicroGraph::InvokeSubgraph), so
  // the op index is the event count modulo the number of ops.
  const int nops = cls_skip::NumOps();
  const int op = nops > 0 ? static_cast<int>(seq_++ % nops) : -1;
  if (op >= 0 && op < kMaxOpIdx) {
    op_cycles_[op] += (uint32_t)dt;
    op_tag_[op] = tag_;
  }
  for (int i = 0; i < n_; ++i) {
    if (e_[i].tag == tag_ || strcmp(e_[i].tag, tag_) == 0) {
      e_[i].cycles += dt;
      e_[i].calls++;
      return;
    }
  }
  if (n_ < kMaxTags) e_[n_++] = {tag_, dt, 1};
}

void OpProfiler::Print() const {
  uint64_t tot = 0;
  for (int i = 0; i < n_; ++i) tot += e_[i].cycles;
  printf("\n---- per-op cycles (all samples) ----\n");
  for (int i = 0; i < n_; ++i) {
    unsigned pm = tot ? (unsigned)(e_[i].cycles * 1000 / tot) : 0;
    printf("%-20s calls=%-5u cycles=", e_[i].tag, (unsigned)e_[i].calls);
    perf_print_cycles(e_[i].cycles);
    printf("  %u.%u%%\n", pm / 10, pm % 10);
  }
  printf("---- per-op-index cycles (all samples) ----\n");
  for (int i = 0; i < kMaxOpIdx; ++i) {
    if (op_tag_[i]) printf("op %3d %-20s %lu\n", i, op_tag_[i], (unsigned long)op_cycles_[i]);
  }
  printf("NPU GEMM calls=%u fallbacks=%u\n", (unsigned)g_npu_gemm_stats.calls,
         (unsigned)g_npu_gemm_stats.fallbacks);
}
