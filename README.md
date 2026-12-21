# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

**Design summary** (details: `docs/design_status.md`)

* NPU (`Platform/hw/srcs/NPU.v`), four engines behind one CUSTOM-0 interface and one AXI master (only one runs at a time):
  * **GEMM** (funct3 = 3): int8 output-stationary engine (4x8 PEs x 4-lane dot = 128 MAC/cycle, multipliers in DSP48 slices) with AXI burst DMA, ping-pong B tiles and bit-exact hardware requantization. Operands are used in place at any byte alignment and any K (rows are funnel-shifted on the way in, the last word padded with -offset; output rows are written with byte strobes), so attention's K = 125 / N = 125 need no copies. Used for every int8 `FULLY_CONNECTED` and `BATCH_MATMUL`.
  * **Element-wise** (`NPU_EW`, funct3 = 4): int8 ADD / SUB / MUL / SQUARED_DIFFERENCE with full / row / column / scalar broadcast operands. Software builds two 256-entry int32 tables with the exact TFLM per-input arithmetic; the engine does the table lookups, the combine and the TFLM requantization.
  * **Softmax rows** (`NPU_SM`, funct3 = 5): per row, max and sum of the TFLM `exp` table (returned to the CPU), then the output stage (SRDHM + rounding shift + clamp) written back with byte strobes. Only TFLM's `GetReciprocal` stays on the CPU, so the result is TFLM's own integer arithmetic.
  * **Strided copy** (`NPU_CP`, funct3 = 6): streams bytes from a (rows x length, pitch) read pattern to a (rows x length, pitch) write pattern through a 256-word FIFO, with <= 64-beat bursts that never cross 4 KiB and posted writes. Used for TRANSPOSE (attention head split / merge, the innermost axis kept) and RESHAPE copies of >= 4 KiB; 4-byte aligned only, anything else stays on the CPU.
* Software drivers: `Platform/sw/project/npu_gemm.{h,cc}`, `npu_ew.{h,cc}`, `npu_sm.{h,cc}`, `npu_cp.{h,cc}` (cache maintenance via Zicbom `cbo.clean` / `cbo.flush`, then a load-use barrier before the NPU instruction; the barrier's token is forced to 0 after the load because the 4-byte global it loads sits in `.sbss`, which the template's crt0 does not clear). Every driver checks the hardware rules and returns false so the caller can run its CPU path instead.
* Fast int8 CPU kernels: `Platform/sw/project/fast_ops.{h,cc}` for ADD / SUB / MUL / SQUARED_DIFFERENCE / MEAN / SOFTMAX / TRANSPOSE / RESHAPE copy. **Bit-exact** with the TFLM reference (strided broadcast walks, 256-entry tables built from the reference arithmetic, monotone step tables for requantization, word-wise sums/copies). On the host simulator every call is compared byte-for-byte with the reference kernel (`host_sim`, `-DFAST_OPS_SELFTEST=1`, real + random inputs).
* Last-layer [CLS] skipping (TA rulings: only query row 0 of the last layer is needed; K / V stay full): `Platform/sw/project/cls_skip.{h,cc}`.
  * **Setup-time preprocessing (not timed):** `cls_skip::Plan()` runs once, right after `AllocateTensors()` in `Platform/sw/app/tflm_runner.cc`. It reads the model graph, checks that the final `STRIDED_SLICE` selects row 0, and propagates "only row 0 is needed" backwards; an op is limited only if every consumer of its output needs row 0 only. No op index is hard-coded, and the model file is unchanged.
  * Each affected kernel opens a `cls_skip::NodeScope` with its output tensor index, which tells the fast paths whether this node is limited. No TFLM framework file (e.g. `micro_graph.cc`) is modified.
  * At run time the limited ops (last layer: Q projection, QK^T, scale/mask/Softmax, PV, output projection, both LayerNorms, FFN) compute only row 0; their other rows are never read.
* Modified TFLM files:
  * `tflite-micro/tensorflow/lite/kernels/internal/reference/fully_connected.h` (adds `FullyConnectedInt8Npu`; row-0-only and large single-row GEMVs also go to the NPU)
  * `tflite-micro/tensorflow/lite/kernels/internal/reference/batch_matmul.h` (int8 path on the NPU; row-0-only)
  * `tflite-micro/tensorflow/lite/micro/kernels/fully_connected.cc` (routes the int8 case to `FullyConnectedInt8Npu`; the stock int8 kernel lives in `integer_ops/fully_connected.h`, which is not in the required-file list)
  * `tflite-micro/tensorflow/lite/micro/kernels/{add.cc, sub.cc, mul_common.cc, squared_difference.cc, reduce_common.cc, softmax.cc}` (int8 case calls `fast_ops`, which uses the element-wise / softmax engines when the hardware rules hold, falling back to the reference kernel when a shape is not covered; each opens a `cls_skip::NodeScope`)
  * `tflite-micro/tensorflow/lite/micro/kernels/elementwise.cc` (RSQRT row-0-only), `reshape.cc` (`fast_ops::CopyBytes`: large aligned copies on the strided copy engine, otherwise a word copy)
  * `Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/{transpose.cc, batch_matmul.cc}` (fast int8 transposes)
* Outside `tflite-micro/`: `Platform/sw/app/tflm_runner.cc` calls `cls_skip::Plan(model)` once after `AllocateTensors()` (before the timed region).
* No model / memory-layout / AXI interface change (the NPU's existing `M_AXI_WSTRB` port is now driven by the GEMM and softmax engines' byte strobes instead of a constant). `host_sim/` is a development-only simulator and is not used by `make prog` / `make run`. `Platform/sw/project/op_profiler.{h,cc}` is an opt-in profiler (`-DNPU_OP_PROFILE=1`), off in the default build.
