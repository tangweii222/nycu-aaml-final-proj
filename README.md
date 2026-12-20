# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

**Design summary** (details: `docs/design_status.md`)

* NPU (`Platform/hw/srcs/NPU.v`): int8 output-stationary GEMM engine (4x8 PEs x 4-lane dot = 128 MAC/cycle) with AXI burst DMA, ping-pong B tiles and bit-exact hardware requantization. Used for every int8 `FULLY_CONNECTED` (batch > 1) and `BATCH_MATMUL`.
* Software driver: `Platform/sw/project/npu_gemm.{h,cc}` (cache maintenance via Zicbom `cbo.clean` / `cbo.flush`; operand padding for non-aligned shapes).
* Modified TFLM files:
  * `tflite-micro/tensorflow/lite/kernels/internal/reference/fully_connected.h` (adds `FullyConnectedInt8Npu`)
  * `tflite-micro/tensorflow/lite/kernels/internal/reference/batch_matmul.h` (int8 path on the NPU)
  * `tflite-micro/tensorflow/lite/micro/kernels/fully_connected.cc` (routes the int8 case to `FullyConnectedInt8Npu`; the stock int8 kernel lives in `integer_ops/fully_connected.h`, which is not in the required-file list)
* No model / memory-layout change. `host_sim/` is a development-only simulator and is not used by `make prog` / `make run`.
