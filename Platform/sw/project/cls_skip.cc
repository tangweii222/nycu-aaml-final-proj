// See cls_skip.h.
#include "cls_skip.h"

#include <stdint.h>

#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/schema/schema_utils.h"

namespace cls_skip {

State g_state;  // zero-initialised, in .bss (see cls_skip.h)
static_assert(sizeof(State) > 8, "State must not be placed in .sbss");

namespace {

constexpr int kMaxOps = 1024;
constexpr int kMaxTensors = 4096;
constexpr int16_t kUnset = -2;  // no consumer seen yet
constexpr int16_t kFull = -1;   // whole tensor needed
// Otherwise need[t] = axis a: only index 0 along axis a of tensor t is needed.

uint8_t g_limited[kMaxOps];     // large: .bss, but written by Plan() anyway
int16_t g_need[kMaxTensors];
uint8_t g_limited_out[kMaxTensors];  // 1: produced by a limited op

// Typed views of g_state.
#define g_model (static_cast<const tflite::Model*>(g_state.model))
#define g_sg (static_cast<const tflite::SubGraph*>(g_state.subgraph))

int Rank(int t) {
  const auto* shape = g_sg->tensors()->Get(t)->shape();
  return shape ? static_cast<int>(shape->size()) : 0;
}
int Dim(int t, int i) { return g_sg->tensors()->Get(t)->shape()->Get(i); }
int Stride(int t, int axis) {  // elements between consecutive indices
  int s = 1;
  for (int i = axis + 1; i < Rank(t); ++i) s *= Dim(t, i);
  return s;
}

// Constant int32 tensor contents (nullptr if not a constant int32 tensor).
const int32_t* ConstI32(int t, int* count) {
  const tflite::Tensor* tensor = g_sg->tensors()->Get(t);
  if (tensor->type() != tflite::TensorType_INT32) return nullptr;
  const auto* buffers = g_model->buffers();
  if (buffers == nullptr || tensor->buffer() >= buffers->size()) return nullptr;
  const auto* data = buffers->Get(tensor->buffer())->data();
  if (data == nullptr || data->size() == 0) return nullptr;
  *count = static_cast<int>(data->size() / 4);
  return reinterpret_cast<const int32_t*>(data->data());
}

void Merge(int t, int16_t v) {
  if (t < 0 || t >= kMaxTensors) return;
  if (g_need[t] == kUnset) {
    g_need[t] = v;
  } else if (g_need[t] != v) {
    g_need[t] = kFull;
  }
}

void AllInputsFull(const tflite::Operator* op) {
  const auto* ins = op->inputs();
  if (ins == nullptr) return;
  for (unsigned j = 0; j < ins->size(); ++j) Merge(ins->Get(j), kFull);
}

// Element-wise style input mapping (right-aligned broadcasting): input I
// keeps "row 0 along axis" only when that axis exists in I and is not a
// broadcast axis.
void MergeElementwise(int in, int out, int v) {
  if (in < 0) return;
  const int axis = v - (Rank(out) - Rank(in));
  if (axis >= 0 && Dim(in, axis) == Dim(out, v)) {
    Merge(in, static_cast<int16_t>(axis));
  } else {
    Merge(in, kFull);
  }
}

// STRIDED_SLICE: returns the input axis (second-to-last) if the slice reads
// exactly index 0 along it.
bool SliceRow0Axis(const tflite::Operator* op, int* axis_out) {
  const auto* ins = op->inputs();
  if (ins == nullptr || ins->size() < 4) return false;
  const auto* opt = op->builtin_options_as_StridedSliceOptions();
  if (opt == nullptr || opt->ellipsis_mask() != 0 || opt->new_axis_mask() != 0) {
    return false;
  }
  const int in = ins->Get(0);
  const int r = Rank(in);
  if (r < 2) return false;
  int nb = 0, ne = 0, ns = 0;
  const int32_t* begin = ConstI32(ins->Get(1), &nb);
  const int32_t* end = ConstI32(ins->Get(2), &ne);
  const int32_t* strides = ConstI32(ins->Get(3), &ns);
  if (!begin || !end || !strides || nb != r || ne != r || ns != r) return false;
  const int k = r - 2;
  const int dim = Dim(in, k);
  if (strides[k] != 1) return false;
  int start = ((opt->begin_mask() >> k) & 1) ? 0 : begin[k];
  if (start < 0) start += dim;
  int stop;
  if ((opt->shrink_axis_mask() >> k) & 1) {
    stop = start + 1;
  } else {
    stop = ((opt->end_mask() >> k) & 1) ? dim : end[k];
    if (stop < 0) stop += dim;
  }
  if (stop > dim) stop = dim;
  if (start != 0 || stop != 1) return false;
  *axis_out = k;
  return true;
}

void AnalyseOp(int i) {
  const tflite::Operator* op = g_sg->operators()->Get(i);
  const auto code =
      tflite::GetBuiltinCode(g_model->operator_codes()->Get(op->opcode_index()));
  const auto* ins = op->inputs();
  const auto* outs = op->outputs();
  if (outs == nullptr || outs->size() != 1 || ins == nullptr) {
    AllInputsFull(op);
    return;
  }

  if (code == tflite::BuiltinOperator_STRIDED_SLICE) {
    int k;
    if (SliceRow0Axis(op, &k)) {
      Merge(ins->Get(0), static_cast<int16_t>(k));
      for (unsigned j = 1; j < ins->size(); ++j) Merge(ins->Get(j), kFull);
    } else {
      AllInputsFull(op);
    }
    return;
  }

  const int out = outs->Get(0);
  int v = (out >= 0 && out < kMaxTensors) ? g_need[out] : kFull;
  if (v == kUnset) v = kFull;  // unused output: be conservative
  if (v < 0) {
    AllInputsFull(op);
    return;
  }
  const int ro = Rank(out);
  const bool second_to_last = (ro >= 2 && v == ro - 2);
  bool limited = false;

  switch (code) {
    case tflite::BuiltinOperator_ADD:
    case tflite::BuiltinOperator_SUB:
    case tflite::BuiltinOperator_MUL:
    case tflite::BuiltinOperator_SQUARED_DIFFERENCE:
    case tflite::BuiltinOperator_RSQRT:
      for (unsigned j = 0; j < ins->size(); ++j) MergeElementwise(ins->Get(j), out, v);
      limited = second_to_last;
      break;

    case tflite::BuiltinOperator_SOFTMAX:
      if (v == ro - 1) {
        AllInputsFull(op);
        return;
      }
      Merge(ins->Get(0), static_cast<int16_t>(v));
      limited = second_to_last;
      break;

    case tflite::BuiltinOperator_MEAN: {
      const auto* opt = op->builtin_options_as_ReducerOptions();
      int na = 0;
      const int32_t* axes = ins->size() > 1 ? ConstI32(ins->Get(1), &na) : nullptr;
      const int in = ins->Get(0);
      bool ok = opt != nullptr && opt->keep_dims() && axes != nullptr &&
                Rank(in) == ro;
      for (int j = 0; ok && j < na; ++j) {
        int a = axes[j] < 0 ? axes[j] + ro : axes[j];
        if (a == v) ok = false;
      }
      if (!ok) {
        AllInputsFull(op);
        return;
      }
      Merge(in, static_cast<int16_t>(v));
      Merge(ins->Get(1), kFull);
      limited = second_to_last;
      break;
    }

    case tflite::BuiltinOperator_FULLY_CONNECTED: {
      const int in = ins->Get(0);
      bool ok = second_to_last && Rank(in) == ro;
      for (int d = 0; ok && d < ro - 1; ++d) ok = Dim(in, d) == Dim(out, d);
      for (int d = 0; ok && d < ro - 2; ++d) ok = Dim(out, d) == 1;
      if (!ok) {
        AllInputsFull(op);
        return;
      }
      Merge(in, static_cast<int16_t>(v));
      for (unsigned j = 1; j < ins->size(); ++j) Merge(ins->Get(j), kFull);
      limited = true;
      break;
    }

    case tflite::BuiltinOperator_BATCH_MATMUL: {
      const auto* opt = op->builtin_options_as_BatchMatMulOptions();
      const int lhs = ins->Get(0);
      if (!second_to_last || opt == nullptr || opt->adj_x() || ins->size() != 2 ||
          Rank(lhs) < 2) {
        AllInputsFull(op);
        return;
      }
      Merge(lhs, static_cast<int16_t>(Rank(lhs) - 2));
      Merge(ins->Get(1), kFull);
      limited = true;
      break;
    }

    case tflite::BuiltinOperator_TRANSPOSE: {
      int np = 0;
      const int32_t* perm = ins->size() > 1 ? ConstI32(ins->Get(1), &np) : nullptr;
      if (perm == nullptr || np != ro || perm[v] < 0 || perm[v] >= ro) {
        AllInputsFull(op);
        return;
      }
      Merge(ins->Get(0), static_cast<int16_t>(perm[v]));
      Merge(ins->Get(1), kFull);
      break;  // data movement only: never limited
    }

    case tflite::BuiltinOperator_RESHAPE: {
      const int in = ins->Get(0);
      int match = -1;
      for (int b = 0; b < Rank(in); ++b) {
        if (Dim(in, b) == Dim(out, v) && Stride(in, b) == Stride(out, v)) {
          match = b;
          break;
        }
      }
      if (match < 0) {
        AllInputsFull(op);
        return;
      }
      Merge(in, static_cast<int16_t>(match));
      for (unsigned j = 1; j < ins->size(); ++j) Merge(ins->Get(j), kFull);
      break;  // data movement only: never limited
    }

    default:
      AllInputsFull(op);
      return;
  }
  if (limited && out >= 0 && out < kMaxTensors) {
    g_limited[i] = 1;
    g_limited_out[out] = 1;
    ++g_state.limited_count;
  }
}

}  // namespace

void Plan(const void* model) {
  if (g_state.planned) return;
  g_state.planned = true;
  g_state.num_ops = 0;
  g_state.limited_count = 0;
  g_state.row0 = false;
  g_state.model = model;
  // Tensor indices identify nodes, so only single-subgraph models qualify.
  if (g_model == nullptr || g_model->subgraphs() == nullptr ||
      g_model->subgraphs()->size() != 1) {
    return;
  }
  g_state.subgraph = g_model->subgraphs()->Get(0);
  if (g_sg->operators() == nullptr || g_sg->tensors() == nullptr) return;
  const int nops = static_cast<int>(g_sg->operators()->size());
  const int nt = static_cast<int>(g_sg->tensors()->size());
  if (nops > kMaxOps || nt > kMaxTensors) return;
  for (int t = 0; t < nt; ++t) {
    g_need[t] = kUnset;
    g_limited_out[t] = 0;
  }
  if (g_sg->outputs()) {
    for (unsigned j = 0; j < g_sg->outputs()->size(); ++j) {
      Merge(g_sg->outputs()->Get(j), kFull);
    }
  }
  for (int i = 0; i < nops; ++i) g_limited[i] = 0;
  // Operators are stored in execution (topological) order, so walking them
  // backwards sees every consumer of a tensor before its producer.
  for (int i = nops - 1; i >= 0; --i) AnalyseOp(i);
  g_state.num_ops = nops;
}

void EnterNode(int output_tensor) {
  g_state.row0 = !g_state.disabled && g_state.num_ops > 0 &&
                 output_tensor >= 0 && output_tensor < kMaxTensors &&
                 g_limited_out[output_tensor] != 0;
}

int NumOps() { return g_state.num_ops; }

int LimitedOps() { return g_state.limited_count; }

bool IsLimited(int op_index) {
  return op_index >= 0 && op_index < g_state.num_ops && g_limited[op_index] != 0;
}

void SetEnabled(bool on) { g_state.disabled = !on; }

}  // namespace cls_skip
