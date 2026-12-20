// Last-layer [CLS]-row skipping (TA rulings #3 and #4 in the final-project
// FAQ: after the final STRIDED_SLICE only row 0 of the last encoder layer is
// read, so ops whose other rows are never consumed may compute row 0 only).
//
// Plan() runs once at AllocateTensors time (MicroGraph::PrepareSubgraphs, not
// timed). It does not hard-code op indices; it analyses the model:
//   1. The STRIDED_SLICE's constant begin/end/strides/masks are read and
//      checked to select exactly index 0 of the input's second-to-last axis.
//   2. That "only row 0 is needed" fact is propagated backwards. A tensor
//      keeps it only if *every* consumer reads only row 0 of it (element-wise
//      ops, MEAN over another axis, SOFTMAX, FC rows, BMM LHS rows; TRANSPOSE
//      and RESHAPE remap the axis). Any other consumer, or a model output,
//      makes the tensor "fully needed" (so K and V stay full).
//   3. An op is limited when its output needs only index 0 of the
//      second-to-last axis and its kernel honours Row0Only() (FC, BMM, ADD,
//      SUB, MUL, SQUARED_DIFFERENCE, MEAN, SOFTMAX, RSQRT).
// Rows that are skipped keep stale data. Only TRANSPOSE/RESHAPE (pure data
// movement) and other limited ops ever read them, so they never reach row 0.
#ifndef PLATFORM_SW_PROJECT_CLS_SKIP_H_
#define PLATFORM_SW_PROJECT_CLS_SKIP_H_

namespace cls_skip {

void Plan(const void* model);  // const tflite::Model*
void BeginOp(int subgraph_index, int op_index);
void EndOp();
int LimitedOps();         // number of ops planned as row-0-only
bool IsLimited(int op_index);
void SetEnabled(bool on);  // host test switch (default on)

// All mutable state lives in one struct larger than 8 bytes. The RISC-V
// toolchain puts smaller zero-initialised globals in .sbss, which the
// template linker script/crt0 do NOT clear (only .bss/.bss.* is zeroed), so
// a lone "bool planned = false" would start with stale DDR contents.
struct State {
  const void* model;
  const void* subgraph;
  int num_ops;
  int limited_count;
  bool planned;
  bool disabled;
  bool row0;  // current op only needs index 0 of the second-to-last axis
  int cur_op;  // index of the op being invoked (for the op profiler)
};
extern State g_state;

inline bool Row0Only() { return g_state.row0; }
inline int CurrentOp() { return g_state.cur_op; }

}  // namespace cls_skip

#endif  // PLATFORM_SW_PROJECT_CLS_SKIP_H_
