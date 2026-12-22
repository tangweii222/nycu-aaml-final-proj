/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <cstring>

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "cls_skip.h"  // AAML: constant-scale attention skip
#include "fast_ops.h"  // AAML: word-wise copy
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {
namespace ops {
namespace micro {
namespace reshape {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

TfLiteStatus ReshapeOutput(TfLiteContext* context, TfLiteNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);
  // Tensorflow's Reshape allows one of the shape components to have the
  // special -1 value, meaning it will be calculated automatically based on the
  // input. Here we calculate what that dimension should be so that the number
  // of output elements in the same as the number of input elements.
  int num_input_elements = NumElements(input);
  TfLiteIntArray* output_shape = output->dims;

  if (NumInputs(node) == 1 &&  // Legacy scalar supported with params.
      output_shape->size == 1 && output_shape->data[0] == 0) {
    // Legacy tflite models use a shape parameter of [0] to indicate scalars,
    // so adjust accordingly. TODO(b/111614235): Allow zero-sized buffers during
    // toco conversion.
    output_shape->size = 0;
  }

  int num_output_elements = 1;
  int stretch_dim = -1;
  for (int i = 0; i < output_shape->size; ++i) {
    int value = output_shape->data[i];
    if (value == -1) {
      TF_LITE_ENSURE_EQ(context, stretch_dim, -1);
      stretch_dim = i;
    } else {
      num_output_elements *= value;
    }
  }
  if (stretch_dim != -1) {
    output_shape->data[stretch_dim] = num_input_elements / num_output_elements;
    num_output_elements *= output_shape->data[stretch_dim];
  }

  TF_LITE_ENSURE_TYPES_EQ(context, input->type, output->type);
  TF_LITE_ENSURE_EQ(context, num_input_elements, num_output_elements);

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE(context, NumInputs(node) == 1 || NumInputs(node) == 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);
  TF_LITE_ENSURE_EQ(context, ReshapeOutput(context, node), kTfLiteOk);
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  // AAML: Q / K reshape of a constant-scale attention block (cls_skip.h).
  cls_skip::NodeScope cls_scope(node->outputs->data[0]);
  if (cls_skip::SkipNode()) return kTfLiteOk;
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kInputTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);

  // TODO(b/162522304): storing input bytes in OpData increases some models
  // significantly, possibly due to alignment issues.
  size_t input_bytes;
  TF_LITE_ENSURE_STATUS(TfLiteTypeSizeOf(input->type, &input_bytes));
  input_bytes *= ElementCount(*input->dims);

  // AAML: head merge in front of a row-0 output projection: only index 0 of
  // output axis a is read. With every axis before a of size 1 that is a
  // prefix of the output, i.e. of the input (same element order).
  const int slice_axis = cls_skip::Slice0Axis();
  if (slice_axis >= 0 && slice_axis < output->dims->size) {
    bool prefix = true;
    size_t inner = 1;
    for (int k = 0; k < output->dims->size; ++k) {
      if (k < slice_axis && output->dims->data[k] != 1) prefix = false;
      if (k > slice_axis) inner *= output->dims->data[k];
    }
    size_t es = 0;
    if (prefix && TfLiteTypeSizeOf(output->type, &es) == kTfLiteOk) {
      const size_t bytes = inner * es;
      if (input->data.raw != output->data.raw && bytes <= input_bytes)
        fast_ops::CopyBytes(output->data.raw, input->data.raw, bytes);
      return kTfLiteOk;
    }
  }

  // Do nothing for in-place reshape.
  if (input->data.raw != output->data.raw) {
    // AAML: when the only reader of the output is the next op and that op's
    // output does not overlap the input buffer, the input buffer is still
    // intact when it is read: hand it on instead of copying. Buffers are fixed
    // after AllocateTensors, so the decision (and the pointer) is the same on
    // every invocation; later invocations take the in-place branch above.
    bool alias = false;
    const int next_out = cls_skip::AliasNext(node->outputs->data[0]);
    if (next_out >= 0 && context->GetEvalTensor != nullptr) {
      const TfLiteEvalTensor* nt = context->GetEvalTensor(context, next_out);
      size_t nbytes = 0;
      if (nt != nullptr && nt->data.raw != nullptr && nt->dims != nullptr &&
          TfLiteTypeSizeOf(nt->type, &nbytes) == kTfLiteOk) {
        nbytes *= ElementCount(*nt->dims);
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(input->data.raw);
        const uintptr_t a1 = a0 + input_bytes;
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(nt->data.raw);
        const uintptr_t b1 = b0 + nbytes;
        alias = a1 <= b0 || b1 <= a0;
      }
    }
    // AAML: otherwise, when the op just before writes the input and only this
    // RESHAPE reads it, and the output buffer overlaps no other tensor live
    // at that op, let that op write straight into the output buffer from the
    // next invocation on (this one still copies). The RESHAPE then finds
    // input == output above and does nothing.
    const int16_t* live = nullptr;
    const int nlive =
        alias ? -1 : cls_skip::ForwardAliasLive(node->outputs->data[0], &live);
    if (nlive >= 0 && context->GetEvalTensor != nullptr) {
      const int x = node->inputs->data[kInputTensor];
      const uintptr_t b0 = reinterpret_cast<uintptr_t>(output->data.raw);
      const uintptr_t b1 = b0 + input_bytes;
      bool safe = true;
      for (int k = 0; k < nlive && safe; ++k) {
        const TfLiteEvalTensor* et = context->GetEvalTensor(context, live[k]);
        size_t tb = 0;
        if (et == nullptr || et->data.raw == nullptr || et->dims == nullptr) continue;
        if (TfLiteTypeSizeOf(et->type, &tb) != kTfLiteOk) { safe = false; break; }
        tb *= ElementCount(*et->dims);
        const uintptr_t t0 = reinterpret_cast<uintptr_t>(et->data.raw);
        if (tb != 0 && t0 < b1 && b0 < t0 + tb) safe = false;
      }
      if (safe) {
        fast_ops::CopyBytes(output->data.raw, input->data.raw, input_bytes);
        TfLiteEvalTensor* xe = context->GetEvalTensor(context, x);
        if (xe != nullptr) xe->data.raw = output->data.raw;
        return kTfLiteOk;
      }
    }
    if (alias) {
      output->data.raw = input->data.raw;
    } else {
      // Otherwise perform reshape with copy.
      fast_ops::CopyBytes(output->data.raw, input->data.raw, input_bytes);  // AAML
    }
  }
  return kTfLiteOk;
}

}  // namespace reshape

TfLiteRegistration Register_RESHAPE() {
  return tflite::micro::RegisterOp(nullptr, reshape::Prepare, reshape::Eval);
}

}  // namespace micro
}  // namespace ops
}  // namespace tflite
