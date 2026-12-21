// Last-layer [CLS]-row skipping (TA rulings #3 and #4 in the final-project
// FAQ: after the final STRIDED_SLICE only row 0 of the last encoder layer is
// read, so ops whose other rows are never consumed may compute row 0 only).
//
// Plan() runs once, right after AllocateTensors() in app/tflm_runner.cc (not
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
// At run time each hooked kernel's Eval opens a NodeScope with its node's
// output tensor index; Row0Only() is true only inside the Eval of a limited
// op. No file outside the op kernels (e.g. micro_graph.cc) is touched.
// Rows that are skipped keep stale data. Only TRANSPOSE/RESHAPE (pure data
// movement) and other limited ops ever read them, so they never reach row 0.
#ifndef PLATFORM_SW_PROJECT_CLS_SKIP_H_
#define PLATFORM_SW_PROJECT_CLS_SKIP_H_

namespace cls_skip {

void Plan(const void* model);  // const tflite::Model*
void EnterNode(int output_tensor);  // node->outputs->data[0]
int NumOps();             // ops in subgraph 0 once planned, else 0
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
};
extern State g_state;

inline bool Row0Only() { return g_state.row0; }

// RAII guard for a kernel's Eval: sets Row0Only() for this node and always
// clears it on return (early returns included).
struct NodeScope {
  explicit NodeScope(int output_tensor) { EnterNode(output_tensor); }
  ~NodeScope() { g_state.row0 = false; }
  NodeScope(const NodeScope&) = delete;
  NodeScope& operator=(const NodeScope&) = delete;
};

}  // namespace cls_skip

#endif  // PLATFORM_SW_PROJECT_CLS_SKIP_H_
