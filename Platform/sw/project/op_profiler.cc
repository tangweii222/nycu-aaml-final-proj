#if TFLM_MODEL_ENABLED  // needs the TFLM sources, prepared only when a model is embedded
#include "op_profiler.h"

#include <stdio.h>
#include <string.h>

#include "cls_skip.h"
#include "npu_cp.h"
#include "npu_ew.h"
#include "npu_sm.h"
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
  printf("NPU GEMM phases: copy_in=%lu cache=%lu run=%lu copy_out=%lu\n",
         (unsigned long)g_npu_gemm_stats.t_copy_in, (unsigned long)g_npu_gemm_stats.t_cache,
         (unsigned long)g_npu_gemm_stats.t_run, (unsigned long)g_npu_gemm_stats.t_copy_out);
#if NPU_OP_PROFILE
  npu_gemm_print_shapes();
  npu_gemm_microbench();
#endif
  extern uint64_t g_sm_mean_prof[6];
  printf("SM rows=%lu stats=%lu recip=%lu out=%lu; MEAN rowsum=%lu finish=%lu\n",
         (unsigned long)g_sm_mean_prof[3], (unsigned long)g_sm_mean_prof[0],
         (unsigned long)g_sm_mean_prof[1], (unsigned long)g_sm_mean_prof[2],
         (unsigned long)g_sm_mean_prof[4], (unsigned long)g_sm_mean_prof[5]);
  extern uint64_t g_softmax_prof[3];
  printf("SOFTMAX phases: tables=%lu max+sum=%lu output=%lu\n", (unsigned long)g_softmax_prof[0],
         (unsigned long)g_softmax_prof[1], (unsigned long)g_softmax_prof[2]);
  printf("NPU SM ops=%u rows=%u cpu_rows=%u\n", (unsigned)g_npu_sm_stats.ops,
         (unsigned)g_npu_sm_stats.rows, (unsigned)g_npu_sm_stats.cpu_rows);
#if NPU_OP_PROFILE
  {
    extern uint64_t g_npu_ew_prof[5];
    printf("NPU EW table copy=%lu\n", (unsigned long)g_npu_ew_prof[4]);
    printf("NPU EW phases: cache=%lu run=%lu big_elems=%lu big_run=%lu\n",
           (unsigned long)g_npu_ew_prof[0], (unsigned long)g_npu_ew_prof[1],
           (unsigned long)g_npu_ew_prof[2], (unsigned long)g_npu_ew_prof[3]);
  }
#endif
  printf("NPU EW calls=%u rejects=%u elems=%lu\n", (unsigned)g_npu_ew_stats.calls,
         (unsigned)g_npu_ew_stats.rejects, (unsigned long)g_npu_ew_stats.elems);
  printf("NPU CP ops=%u runs=%u sum_runs=%u rejects=%u KiB=%u\n", (unsigned)g_npu_cp_stats.ops,
         (unsigned)g_npu_cp_stats.runs, (unsigned)g_npu_cp_stats.sum_runs,
         (unsigned)g_npu_cp_stats.rejects, (unsigned)g_npu_cp_stats.kbytes);
}

#endif  // TFLM_MODEL_ENABLED
