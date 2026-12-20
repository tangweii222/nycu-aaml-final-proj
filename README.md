# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

**Design summary** (details: `docs/design_status.md`)

* NPU (`Platform/hw/srcs/NPU.v`): int8 output-stationary GEMM engine (4x8 PEs x 4-lane dot = 128 MAC/cycle) with AXI burst DMA, ping-pong B tiles and bit-exact hardware requantization. Used for every int8 `FULLY_CONNECTED` (batch > 1) and `BATCH_MATMUL`.
* Software driver: `Platform/sw/project/npu_gemm.{h,cc}` (cache maintenance via Zicbom `cbo.clean` / `cbo.flush`; operand padding for non-aligned shapes).
* Fast int8 CPU kernels: `Platform/sw/project/fast_ops.{h,cc}` for ADD / SUB / MUL / SQUARED_DIFFERENCE / MEAN / SOFTMAX / TRANSPOSE / RESHAPE copy. **Bit-exact** with the TFLM reference (strided broadcast walks, 256-entry tables built from the reference arithmetic, monotone step tables for requantization, word-wise sums/copies). On the host simulator every call is compared byte-for-byte with the reference kernel (`host_sim`, `-DFAST_OPS_SELFTEST=1`, real + random inputs).
* Last-layer [CLS] skipping (TA rulings: only query row 0 of the last layer is needed; K / V stay full): `Platform/sw/project/cls_skip.{h,cc}`.
  * **Prepare-time preprocessing (not timed):** `cls_skip::Plan()` runs once inside `AllocateTensors()` (`MicroGraph::PrepareSubgraphs`). It reads the model graph, checks that the final `STRIDED_SLICE` selects row 0, and propagates "only row 0 is needed" backwards; an op is limited only if every consumer of its output needs row 0 only. No op index is hard-coded, and the model file is unchanged.
  * At run time the limited ops (last layer: Q projection, QK^T, scale/mask/Softmax, PV, output projection, both LayerNorms, FFN) compute only row 0; their other rows are never read.
* Modified TFLM files:
  * `tflite-micro/tensorflow/lite/kernels/internal/reference/fully_connected.h` (adds `FullyConnectedInt8Npu`; row-0-only and large single-row GEMVs also go to the NPU)
  * `tflite-micro/tensorflow/lite/kernels/internal/reference/batch_matmul.h` (int8 path on the NPU; row-0-only)
  * `tflite-micro/tensorflow/lite/micro/kernels/fully_connected.cc` (routes the int8 case to `FullyConnectedInt8Npu`; the stock int8 kernel lives in `integer_ops/fully_connected.h`, which is not in the required-file list)
  * `tflite-micro/tensorflow/lite/micro/kernels/{add.cc, sub.cc, mul_common.cc, squared_difference.cc, reduce_common.cc, softmax.cc}` (int8 case calls `fast_ops`, falling back to the reference kernel when a shape is not covered)
  * `tflite-micro/tensorflow/lite/micro/kernels/elementwise.cc` (RSQRT row-0-only), `reshape.cc` (word copy)
  * `tflite-micro/tensorflow/lite/micro/micro_graph.cc` (calls `cls_skip::Plan` in `PrepareSubgraphs`, and `cls_skip::BeginOp/EndOp` around each op)
  * `Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/{transpose.cc, batch_matmul.cc}` (fast int8 transposes)
* No model / memory-layout / AXI change. `host_sim/` is a development-only simulator and is not used by `make prog` / `make run`. `Platform/sw/project/op_profiler.{h,cc}` is an opt-in profiler (`-DNPU_OP_PROFILE=1`), off in the default build.
