// Opt-in per-op cycle profiler for on-board measurement.
// Enable with `APP_DEFINES += -DNPU_OP_PROFILE=1` in project.mk (local only);
// default builds are unchanged so the graded output format is untouched.
//
// Instantiate it as a local (stack) object next to the MicroInterpreter.
// Do not make it a global: runtime/linker.ld keeps no .init_array, so a global
// object with a vtable is never constructed.
#ifndef PLATFORM_SW_PROJECT_OP_PROFILER_H_
#define PLATFORM_SW_PROJECT_OP_PROFILER_H_

#include <stdint.h>

#include "tensorflow/lite/micro/micro_profiler_interface.h"

class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override;
  void EndEvent(uint32_t event_handle) override;
  void Print() const;

 private:
  static constexpr int kMaxTags = 24;
  struct Entry {
    const char* tag;
    uint64_t cycles;
    uint32_t calls;
  };
  const char* tag_ = "";
  uint64_t t0_ = 0;
  Entry e_[kMaxTags] = {};
  int n_ = 0;
  // Per op index (subgraph 0), summed over all samples.
  static constexpr int kMaxOpIdx = 400;
  uint32_t op_cycles_[kMaxOpIdx] = {};
  const char* op_tag_[kMaxOpIdx] = {};
  uint32_t seq_ = 0;
};

#endif  // PLATFORM_SW_PROJECT_OP_PROFILER_H_
