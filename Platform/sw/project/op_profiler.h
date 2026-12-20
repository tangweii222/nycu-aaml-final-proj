// Opt-in per-op cycle profiler for on-board measurement.
// Enable with `APP_DEFINES += -DNPU_OP_PROFILE=1` in project.mk (local only);
// default builds are unchanged so the graded output format is untouched.
#ifndef PLATFORM_SW_PROJECT_OP_PROFILER_H_
#define PLATFORM_SW_PROJECT_OP_PROFILER_H_
#include "tensorflow/lite/micro/micro_profiler_interface.h"

tflite::MicroProfilerInterface* op_profiler_get();
void op_profiler_reset();
void op_profiler_print();
#endif
