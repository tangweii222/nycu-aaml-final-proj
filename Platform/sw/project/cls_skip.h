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
//
// Constant attention scale (TA rulings #1 and #2). Plan() also looks for the
// pattern  BMM(Q,K^T) -> MUL(scale) -> {ADD...} -> SOFTMAX -> BMM(P,V) ->
// {TRANSPOSE, RESHAPE} -> FULLY_CONNECTED. If the scale MUL's int8 output is
// the same for all 256 input values (checked with the node's own quantization
// parameters and TFLM's int8 MUL arithmetic) and every other ADD input is
// broadcast along the query axis, then every query row (and head) of the
// SOFTMAX input is identical, so:
//   * the QK^T BMM and every op that only feeds it (Q / K FULLY_CONNECTED,
//     RESHAPE, TRANSPOSE) are skipped (SkipNode()). The scale MUL still runs
//     on row 0 of each head; it reads whatever is in the QK^T buffer, which is
//     fine because its output does not depend on its input.
//   * the MUL, ADDs, SOFTMAX and the PV BMM compute row 0 of each head only.
//   * the output-projection FULLY_CONNECTED computes row 0 and copies it to
//     the other rows (BroadcastRow0()), so the residual ADD sees full data.
// Nothing here depends on the input sample: the constant comes from model
// parameters, and the query-axis broadcast from tensor shapes.
#ifndef PLATFORM_SW_PROJECT_CLS_SKIP_H_
#define PLATFORM_SW_PROJECT_CLS_SKIP_H_

#include <stdint.h>

namespace cls_skip {

void Plan(const void* model);  // const tflite::Model*
void EnterNode(int output_tensor);  // node->outputs->data[0]
int NumOps();
// For a RESHAPE output read only by the very next op: that op's output tensor
// (the RESHAPE may then hand its input buffer on instead of copying, if that
// output does not overlap it), else -1.
int AliasNext(int reshape_output);
// For a RESHAPE output: the index of the op just before the RESHAPE when that
// op (FULLY_CONNECTED or TRANSPOSE, no scratch buffers) writes the RESHAPE's
// input and only the RESHAPE reads it, else -1. If the RESHAPE's output buffer
// overlaps no other tensor live at that op (LiveAt), the producer may write
// straight into it.
int ForwardAliasProducer(int reshape_output);
// The tensors other than the RESHAPE's input live at that producer (*tensors,
// count returned), or -1 when ForwardAliasProducer is -1.
int ForwardAliasLive(int reshape_output, const int16_t** tensors);             // ops in subgraph 0 once planned, else 0
int LimitedOps();         // number of ops planned as row-0-only
bool IsLimited(int op_index);
void SetEnabled(bool on);  // host test switch (default on)
void SetAttnEnabled(bool on);  // host test switch for the attention part
int AttnLayers();         // attention blocks using the constant-scale path
int SkippedOps();         // ops skipped by it
bool IsSkipped(int op_index);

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
  bool attn_disabled;
  bool row0;  // current op only needs index 0 of the second-to-last axis
  bool skip;  // current op's output is never read: do nothing
  bool bcast;  // compute row 0, then copy it to every row
  int slice0_axis;  // data movement: only index 0 of this output axis is read (-1: all)
  int attn_layers;
  int skipped_count;
};
extern State g_state;

inline bool Row0Only() { return g_state.row0; }
inline bool SkipNode() { return g_state.skip; }
inline bool BroadcastRow0() { return g_state.bcast; }
inline int Slice0Axis() { return g_state.slice0_axis; }

// RAII guard for a kernel's Eval: sets Row0Only() for this node and always
// clears it on return (early returns included).
struct NodeScope {
  explicit NodeScope(int output_tensor) { EnterNode(output_tensor); }
  ~NodeScope() {
    g_state.row0 = false;
    g_state.skip = false;
    g_state.bcast = false;
    g_state.slice0_axis = -1;
  }
  NodeScope(const NodeScope&) = delete;
  NodeScope& operator=(const NodeScope&) = delete;
};

#if defined(HOST_SIM)
// Host simulator only: hashes a kernel's full output (when it computed all
// rows) so the host can compare every hidden state, not just the logits.
void HostDebugTensor(int tensor, const void* data, int bytes);  // host_main.cc
struct DebugScope {
  DebugScope(int tensor, const void* data, int bytes)
      : t(tensor), d(data), n(bytes) {}
  ~DebugScope() {
    if (!g_state.row0 && !g_state.skip) HostDebugTensor(t, d, n);
  }
  int t;
  const void* d;
  int n;
};
#endif

}  // namespace cls_skip

#endif  // PLATFORM_SW_PROJECT_CLS_SKIP_H_
