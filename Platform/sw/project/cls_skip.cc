#if TFLM_MODEL_ENABLED  // needs the TFLM sources, prepared only when a model is embedded
// See cls_skip.h.
#include "cls_skip.h"

#include <stdint.h>

#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/types.h"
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
// Constant attention scale (see cls_skip.h).
uint8_t g_skipped[kMaxOps];
uint8_t g_skip_out[kMaxTensors];   // produced by a skipped op
uint8_t g_attn_row0_out[kMaxTensors];  // row 0 per head, attention path
uint8_t g_bcast_out[kMaxTensors];  // row 0, then copied to every row
int16_t g_producer[kMaxTensors];   // op index, -1 for constants / inputs
int16_t g_consumers[kMaxTensors];  // number of op inputs reading it
int16_t g_consumer[kMaxTensors];   // one of them (the only one if count 1)
int16_t g_skipped_consumers[kMaxTensors];
// RESHAPE outputs whose only reader is the next op: that op's output tensor,
// else -1 (see AliasNext).
int16_t g_alias_next[kMaxTensors];
// Head-merge TRANSPOSE / RESHAPE outputs in front of a row-0 output
// projection: only index 0 of this axis is read (Slice0Axis), else -1.
int8_t g_slice0_axis[kMaxTensors];
// RESHAPE outputs whose input is written by the op just before it and read
// only by the RESHAPE: that producer's op index, else -1 (ForwardAliasProducer).
int16_t g_fwd_producer[kMaxTensors];
int16_t g_last_use[kMaxTensors];  // last op reading t (num_ops: graph output)
int g_num_tensors = 0;
// Per forward-alias RESHAPE output: the tensors (other than its input) live
// at the producer, g_live_pool[g_live_off[o] .. + g_live_cnt[o]).
constexpr int kLivePool = 4096;
int16_t g_live_pool[kLivePool];
int16_t g_live_off[kMaxTensors];
int16_t g_live_cnt[kMaxTensors];
uint8_t g_graph_out[kMaxTensors];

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

// ---- constant attention scale -------------------------------------------

tflite::BuiltinOperator Code(int op_index) {
  const tflite::Operator* op = g_sg->operators()->Get(op_index);
  return tflite::GetBuiltinCode(g_model->operator_codes()->Get(op->opcode_index()));
}
int In(int op_index, int j) {
  const auto* ins = g_sg->operators()->Get(op_index)->inputs();
  return (ins != nullptr && j < static_cast<int>(ins->size())) ? ins->Get(j) : -1;
}
int NumIn(int op_index) {
  const auto* ins = g_sg->operators()->Get(op_index)->inputs();
  return ins ? static_cast<int>(ins->size()) : 0;
}
int Out(int op_index) {
  const auto* outs = g_sg->operators()->Get(op_index)->outputs();
  return (outs != nullptr && outs->size() == 1) ? outs->Get(0) : -1;
}
bool Valid(int t) { return t >= 0 && t < kMaxTensors; }

bool IsGraphInput(int t) {
  const auto* ins = g_sg->inputs();
  if (ins == nullptr) return false;
  for (unsigned j = 0; j < ins->size(); ++j)
    if (ins->Get(j) == t) return true;
  return false;
}

// The only consumer of t, or -1 (none, several, or a graph output).
int SoleConsumer(int t) {
  if (!Valid(t) || g_graph_out[t] || g_consumers[t] != 1) return -1;
  return g_consumer[t];
}

bool SameShape(int a, int b) {
  if (Rank(a) != Rank(b)) return false;
  for (int i = 0; i < Rank(a); ++i) {
    if (Dim(a, i) != Dim(b, i)) return false;
  }
  return true;
}

bool Int8Quant(int t, float* scale, int32_t* zero_point) {
  const tflite::Tensor* tensor = g_sg->tensors()->Get(t);
  if (tensor->type() != tflite::TensorType_INT8) return false;
  const auto* q = tensor->quantization();
  if (q == nullptr || q->scale() == nullptr || q->zero_point() == nullptr ||
      q->scale()->size() != 1 || q->zero_point()->size() != 1) {
    return false;
  }
  *scale = q->scale()->Get(0);
  *zero_point = static_cast<int32_t>(q->zero_point()->Get(0));
  return true;
}

// Constant int8 scalar (one element) tensor contents.
bool ConstI8Scalar(int t, int8_t* value) {
  const tflite::Tensor* tensor = g_sg->tensors()->Get(t);
  if (tensor->type() != tflite::TensorType_INT8) return false;
  const auto* buffers = g_model->buffers();
  if (buffers == nullptr || tensor->buffer() >= buffers->size()) return false;
  const auto* data = buffers->Get(tensor->buffer())->data();
  if (data == nullptr || data->size() != 1) return false;
  *value = static_cast<int8_t>(data->Get(0));
  return true;
}

// True if the int8 MUL op m, with its non-constant input x, gives the same
// output for all 256 values of x. Same arithmetic as mul_common.cc's
// CalculateOpDataMul + EvalMulQuantizedReference (fast_ops::MulInt8 is
// bit-exact with it).
bool MulIsConstant(int m, int x_slot, int c_slot) {
  const auto* opt = g_sg->operators()->Get(m)->builtin_options_as_MulOptions();
  if (opt == nullptr ||
      opt->fused_activation_function() != tflite::ActivationFunctionType_NONE) {
    return false;
  }
  int8_t c;
  if (!ConstI8Scalar(In(m, c_slot), &c)) return false;
  float s1, s2, so;
  int32_t z1, z2, zo;
  if (!Int8Quant(In(m, 0), &s1, &z1) || !Int8Quant(In(m, 1), &s2, &z2) ||
      !Int8Quant(Out(m), &so, &zo)) {
    return false;
  }
  tflite::ArithmeticParams p = {};
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  p.input1_offset = -z1;
  p.input2_offset = -z2;
  p.output_offset = zo;
  const double real = static_cast<double>(s1) * static_cast<double>(s2) /
                      static_cast<double>(so);
  tflite::QuantizeMultiplier(real, &p.output_multiplier, &p.output_shift);
  int8_t a[256], b[256], o[256];
  for (int v = 0; v < 256; ++v) {
    const int8_t x = static_cast<int8_t>(v - 128);
    a[v] = (x_slot == 0) ? x : c;
    b[v] = (x_slot == 0) ? c : x;
  }
  tflite::reference_integer_ops::MulElementwise(256, p, a, b, o);
  for (int v = 1; v < 256; ++v) {
    if (o[v] != o[0]) return false;
  }
  return true;
}

// Does element-wise input `in` stay constant along output axis `axis`?
bool BroadcastAlong(int in, int out, int axis) {
  const int a = axis - (Rank(out) - Rank(in));
  return a < 0 || Dim(in, a) == 1;
}

// Output axis of a TRANSPOSE / RESHAPE that carries input axis `axis`.
int MapAxis(int op_index, int axis) {
  const int in = In(op_index, 0), out = Out(op_index);
  const int ro = Rank(out);
  if (Code(op_index) == tflite::BuiltinOperator_TRANSPOSE) {
    int np = 0;
    const int32_t* perm = ConstI32(In(op_index, 1), &np);
    if (perm == nullptr || np != ro) return -1;
    for (int j = 0; j < ro; ++j) {
      if (perm[j] == axis) return j;
    }
    return -1;
  }
  for (int b = 0; b < ro; ++b) {
    if (Dim(out, b) == Dim(in, axis) && Stride(out, b) == Stride(in, axis)) {
      return b;
    }
  }
  return -1;
}

// Tries the pattern rooted at scale MUL m. Marks it and returns true on
// success; marks nothing otherwise.
bool TryAttention(int m) {
  if (NumIn(m) != 2 || Out(m) < 0) return false;
  int x_slot = -1;
  int8_t dummy;
  if (ConstI8Scalar(In(m, 1), &dummy)) x_slot = 0;
  else if (ConstI8Scalar(In(m, 0), &dummy)) x_slot = 1;
  if (x_slot < 0) return false;
  const int x = In(m, x_slot);
  const int mo = Out(m);
  if (!Valid(x) || !Valid(mo) || !SameShape(x, mo) || Rank(mo) < 2) return false;
  const int qk = g_producer[x];
  if (qk < 0 || Code(qk) != tflite::BuiltinOperator_BATCH_MATMUL ||
      SoleConsumer(x) != m) {
    return false;
  }
  if (!MulIsConstant(m, x_slot, 1 - x_slot)) return false;

  int row0_ops[16];
  int nrow0 = 0;
  row0_ops[nrow0++] = m;
  const int qaxis = Rank(mo) - 2;  // query axis

  // Element-wise ops up to SOFTMAX: every other input broadcast along qaxis.
  int cur = mo;
  int op = SoleConsumer(cur);
  while (op >= 0 && (Code(op) == tflite::BuiltinOperator_ADD ||
                     Code(op) == tflite::BuiltinOperator_SUB ||
                     Code(op) == tflite::BuiltinOperator_MUL)) {
    const int o = Out(op);
    if (!Valid(o) || !SameShape(o, cur) || nrow0 >= 12) return false;
    for (int j = 0; j < NumIn(op); ++j) {
      const int in = In(op, j);
      if (in != cur && !BroadcastAlong(in, o, qaxis)) return false;
    }
    row0_ops[nrow0++] = op;
    cur = o;
    op = SoleConsumer(cur);
  }
  if (op < 0 || Code(op) != tflite::BuiltinOperator_SOFTMAX) return false;
  const int so = Out(op);
  if (!Valid(so) || !SameShape(so, cur)) return false;
  row0_ops[nrow0++] = op;

  // PV: SOFTMAX output is the BMM's LHS.
  const int pv = SoleConsumer(so);
  if (pv < 0 || Code(pv) != tflite::BuiltinOperator_BATCH_MATMUL ||
      In(pv, 0) != so || NumIn(pv) != 2) {
    return false;
  }
  const auto* bopt = g_sg->operators()->Get(pv)->builtin_options_as_BatchMatMulOptions();
  const int pvo = Out(pv);
  if (bopt == nullptr || bopt->adj_x() || !Valid(pvo) || Rank(pvo) != Rank(so) ||
      Dim(pvo, qaxis) != Dim(so, qaxis)) {
    return false;
  }
  row0_ops[nrow0++] = pv;

  // Head merge (TRANSPOSE / RESHAPE) up to the output projection.
  cur = pvo;
  int axis = qaxis;
  op = SoleConsumer(cur);
  int merge_out[8], merge_axis[8], nmerge = 0;
  while (op >= 0 && (Code(op) == tflite::BuiltinOperator_TRANSPOSE ||
                     Code(op) == tflite::BuiltinOperator_RESHAPE)) {
    axis = MapAxis(op, axis);
    if (axis < 0 || !Valid(Out(op))) return false;
    cur = Out(op);
    if (nmerge < 8) {
      merge_out[nmerge] = cur;
      merge_axis[nmerge++] = axis;
    }
    op = SoleConsumer(cur);
  }
  if (op < 0 || Code(op) != tflite::BuiltinOperator_FULLY_CONNECTED) return false;
  const int fo = Out(op);
  const int r = Rank(cur);
  if (!Valid(fo) || r < 2 || axis != r - 2 || Rank(fo) != r) return false;
  for (int d = 0; d < r - 1; ++d) {
    if (Dim(cur, d) != Dim(fo, d)) return false;
  }
  for (int d = 0; d < r - 2; ++d) {
    if (Dim(fo, d) != 1) return false;
  }
  const int fc = op;

  // Matched: mark.
  for (int k = 0; k < nrow0; ++k) g_attn_row0_out[Out(row0_ops[k])] = 1;
  // The projection reads row 0 of its input only, so the head merge needs
  // to produce only index 0 of the query axis (its image in each tensor).
  for (int k = 0; k < nmerge; ++k) g_slice0_axis[merge_out[k]] = static_cast<int8_t>(merge_axis[k]);
  // The [CLS] pass may already limit the projection (last layer): then its
  // other rows are never read and need no copy.
  if (g_limited_out[fo]) {
    g_attn_row0_out[fo] = 1;
  } else {
    g_bcast_out[fo] = 1;
  }
  (void)fc;
  g_skipped[qk] = 1;
  ++g_state.attn_layers;
  return true;
}

void MarkSkipped(int i) {
  g_skipped[i] = 1;
  const int o = Out(i);
  if (Valid(o)) g_skip_out[o] = 1;
  ++g_state.skipped_count;
  for (int j = 0; j < NumIn(i); ++j) {
    const int t = In(i, j);
    if (Valid(t)) ++g_skipped_consumers[t];
  }
}

void PlanAttention(int nops, int nt) {
  for (int t = 0; t < nt; ++t) {
    g_producer[t] = -1;
    g_consumers[t] = 0;
    g_consumer[t] = -1;
    g_skipped_consumers[t] = 0;
    g_skip_out[t] = 0;
    g_attn_row0_out[t] = 0;
    g_bcast_out[t] = 0;
    g_graph_out[t] = 0;
    g_slice0_axis[t] = -1;
  }
  if (g_sg->outputs()) {
    for (unsigned j = 0; j < g_sg->outputs()->size(); ++j) {
      const int t = g_sg->outputs()->Get(j);
      if (Valid(t)) g_graph_out[t] = 1;
    }
  }
  for (int i = 0; i < nops; ++i) {
    g_skipped[i] = 0;
    const auto* outs = g_sg->operators()->Get(i)->outputs();
    if (outs) {
      for (unsigned j = 0; j < outs->size(); ++j) {
        const int t = outs->Get(j);
        if (Valid(t)) g_producer[t] = static_cast<int16_t>(i);
      }
    }
    for (int j = 0; j < NumIn(i); ++j) {
      const int t = In(i, j);
      if (!Valid(t)) continue;
      ++g_consumers[t];
      g_consumer[t] = static_cast<int16_t>(i);
    }
  }
  for (int i = 0; i < nops; ++i) {
    if (Code(i) == tflite::BuiltinOperator_MUL) TryAttention(i);
  }
  // Skip the QK^T BMMs (seeded above), then, walking backwards, every
  // data-movement / matmul op whose output is read only by skipped ops.
  for (int i = nops - 1; i >= 0; --i) {
    if (g_skipped[i]) {
      g_skipped[i] = 0;
      MarkSkipped(i);
      continue;
    }
    const auto c = Code(i);
    if (c != tflite::BuiltinOperator_FULLY_CONNECTED &&
        c != tflite::BuiltinOperator_RESHAPE &&
        c != tflite::BuiltinOperator_TRANSPOSE &&
        c != tflite::BuiltinOperator_BATCH_MATMUL) {
      continue;
    }
    const int o = Out(i);
    if (!Valid(o) || g_graph_out[o] || g_consumers[o] == 0 ||
        g_skipped_consumers[o] != g_consumers[o]) {
      continue;
    }
    MarkSkipped(i);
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
  g_state.attn_layers = 0;
  g_state.skipped_count = 0;
  PlanAttention(nops, nt);
  // RESHAPE whose output is read only by the next op (g_consumers counts
  // every op input; PlanAttention filled it).
  for (int t = 0; t < nt; ++t) {
    g_alias_next[t] = -1;
    g_fwd_producer[t] = -1;
    g_last_use[t] = g_graph_out[t] ? static_cast<int16_t>(nops) : g_producer[t];
  }
  for (int i = 0; i < nops; ++i) {
    for (int j = 0; j < NumIn(i); ++j) {
      const int t = In(i, j);
      if (Valid(t) && g_last_use[t] < i) g_last_use[t] = static_cast<int16_t>(i);
    }
  }
  g_num_tensors = nt;
  for (int i = 0; i + 1 < nops; ++i) {
    if (Code(i) != tflite::BuiltinOperator_RESHAPE) continue;
    const int o = Out(i);
    const int next_out = Out(i + 1);
    if (Valid(o) && Valid(next_out) && SoleConsumer(o) == i + 1)
      g_alias_next[o] = static_cast<int16_t>(next_out);
  }
  int live_used = 0;
  for (int i = 1; i < nops; ++i) {
    if (Code(i) != tflite::BuiltinOperator_RESHAPE) continue;
    const int o = Out(i);
    const int x = In(i, 0);
    const int p = i - 1;
    const auto pc = Code(p);
    // FULLY_CONNECTED (int8 filters: no scratch buffer) and TRANSPOSE write
    // only their output tensor.
    if (Valid(o) && Valid(x) && Out(p) == x && SoleConsumer(x) == i &&
        (pc == tflite::BuiltinOperator_FULLY_CONNECTED ||
         pc == tflite::BuiltinOperator_TRANSPOSE)) {
      const int off = live_used;
      for (int t = 0; t < nt; ++t) {
        if (t == x || !(g_producer[t] <= p && g_last_use[t] >= p)) continue;
        // constants (no producer, not a graph input) are not in the arena
        if (g_producer[t] < 0 && !IsGraphInput(t)) continue;
        if (live_used >= kLivePool) { live_used = -1; break; }
        g_live_pool[live_used++] = static_cast<int16_t>(t);
      }
      if (live_used < 0) break;  // pool full: no more forward aliasing
      g_fwd_producer[o] = static_cast<int16_t>(p);
      g_live_off[o] = static_cast<int16_t>(off);
      g_live_cnt[o] = static_cast<int16_t>(live_used - off);
    }
  }
  g_state.num_ops = nops;
}

void EnterNode(int output_tensor) {
  const bool ok = !g_state.disabled && g_state.num_ops > 0 &&
                  output_tensor >= 0 && output_tensor < kMaxTensors;
  const bool attn = ok && !g_state.attn_disabled;
  g_state.row0 = ok && (g_limited_out[output_tensor] != 0 ||
                        (attn && g_attn_row0_out[output_tensor] != 0));
  g_state.skip = attn && g_skip_out[output_tensor] != 0;
  g_state.bcast = attn && g_bcast_out[output_tensor] != 0;
  g_state.slice0_axis = attn ? g_slice0_axis[output_tensor] : -1;
  // A broadcast node's input rows are all identical, so it computes row 0
  // only and the kernel copies it to the other rows.
  if (g_state.bcast) g_state.row0 = true;
}

int NumOps() { return g_state.num_ops; }

int ForwardAliasProducer(int reshape_output) {
  if (g_state.disabled || g_state.num_ops <= 0 || !Valid(reshape_output)) return -1;
  return g_fwd_producer[reshape_output];
}

int ForwardAliasLive(int reshape_output, const int16_t** tensors) {
  if (ForwardAliasProducer(reshape_output) < 0) return -1;
  *tensors = g_live_pool + g_live_off[reshape_output];
  return g_live_cnt[reshape_output];
}

int AliasNext(int reshape_output) {
  if (g_state.disabled || g_state.num_ops <= 0 || !Valid(reshape_output)) return -1;
  return g_alias_next[reshape_output];
}

int LimitedOps() { return g_state.limited_count; }

bool IsLimited(int op_index) {
  return op_index >= 0 && op_index < g_state.num_ops && g_limited[op_index] != 0;
}

void SetEnabled(bool on) { g_state.disabled = !on; }

void SetAttnEnabled(bool on) { g_state.attn_disabled = !on; }

int AttnLayers() { return g_state.attn_layers; }

int SkippedOps() { return g_state.skipped_count; }

bool IsSkipped(int op_index) {
  return op_index >= 0 && op_index < g_state.num_ops && g_skipped[op_index] != 0;
}

}  // namespace cls_skip

#endif  // TFLM_MODEL_ENABLED
