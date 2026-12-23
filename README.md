# Final Project: BERT-Medium Accelerator

An NPU and matching TFLM kernels that run an int8 BERT-Medium text classifier (sequence length 125) on a RISC-V SoC, on the Arty A7-100T FPGA board. The five public test inputs take 1.994 s in total at 70 MHz and all pass the golden check; the unmodified software-only template takes 4,048.8 s at 65 MHz. Built on the AAML 2026 (NYCU) final project template.

## Build and Run

Needs Vivado, a `riscv64-unknown-elf` toolchain, Python 3, Perl and an Arty A7-100T.

1. Select the model: create `Platform/sw/project.mk` (ignored by git, see `Platform/sw/project.mk.example`) with

   ```make
   MODEL_DIR := models
   MODEL_FILE := bert_medium_int8.tflite
   MODEL_PROFILE := bert_stream_fe
   TENSOR_ARENA_SIZE := 8000000
   TARGET_PREFIX := riscv64-unknown-elf
   USE_SOFTWARE_CFU := 0
   ```

2. Build the bitstream and program the board, then build the firmware, upload it and open the console:

   ```bash
   cd Platform
   make prog
   make run
   ```

3. Type `t` in the console menu to run the five test inputs.

Run `make prog` before **every** `make run`. A second `make run` on an already used board can stop right after the upload; programming again (no new synthesis) fixes it. Both targets stop any running `vivado` / `hw_server` process.

**Without a board:** `cd host_sim && make -j8 && ./build/bert_host` runs the same kernels on an x86 host with a C model of the NPU, and `make run` in `host_sim/rtl_tb` tests `NPU.v` with Verilator.

## Additional Comment

**Design summary** (details: `docs/design_status.md`)

* NPU (`Platform/hw/srcs/NPU.v`), four engines behind one CUSTOM-0 interface and one AXI master (only one runs at a time):
  * **GEMM** (funct3 = 3): int8 output-stationary engine (4x13 PEs x 4-lane dot = 208 MAC/cycle, multipliers in DSP48 slices) with AXI burst DMA, ping-pong B tiles and bit-exact hardware requantization. Operands are used in place at any byte alignment and any K (rows are funnel-shifted on the way in, the last word padded with -offset; output rows are written with byte strobes), so attention's K = 125 / N = 125 need no copies. Used for every int8 `FULLY_CONNECTED` and `BATCH_MATMUL`.
  * **Element-wise** (`NPU_EW`, funct3 = 4): int8 ADD / SUB / MUL / SQUARED_DIFFERENCE with full / row / column / scalar broadcast operands. Software builds two 256-entry int32 tables with the exact TFLM per-input arithmetic; the engine does the table lookups, the combine and the TFLM requantization.
  * **Softmax rows** (`NPU_SM`, funct3 = 5): per row, max and sum of the TFLM `exp` table (returned to the CPU), then the output stage (SRDHM + rounding shift + clamp) written back with byte strobes. Only TFLM's `GetReciprocal` stays on the CPU, so the result is TFLM's own integer arithmetic.
  * **Strided copy** (`NPU_CP`, funct3 = 6): streams bytes from a (rows x length, pitch) read pattern to a (rows x length, pitch) write pattern through a 256-word FIFO, with <= 64-beat bursts that never cross 4 KiB and posted writes. Used for TRANSPOSE (attention head split / merge, the innermost axis kept) and RESHAPE copies of >= 4 KiB; 4-byte aligned only, anything else stays on the CPU. A second start command (RUN_SUM, funct7 = 6) reads the same pattern but writes one int32 per read row, the sum of its signed bytes: MEAN (both LayerNorm means) gets its row sums from it, and only the final TFLM float step stays on the CPU.
* Clock: **70 MHz** (`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`; timing met: WNS +0.022 ns / WHS +0.017 ns). Result on the board: 139,589,295 cycles for the 5 samples = 1.994 s, 5/5 PASS. To reach 70 MHz, three CPU files were changed for timing only: `CPU.v` (local re-timed reset), `MEM.v` (the D-cache address select is a single register instead of the dispatch decode), `Backend_top.v` (the RAS return check uses the register value directly; a `jalr` with a nonzero offset falls back to the existing flush path). The NPU got the same local reset and a two-stage softmax max.
* Software drivers: `Platform/sw/project/npu_gemm.{h,cc}`, `npu_ew.{h,cc}`, `npu_sm.{h,cc}`, `npu_cp.{h,cc}` (cache maintenance via Zicbom `cbo.clean` / `cbo.flush` for small ranges and one whole-D-cache walk per operation for large ones, see the next item; then a load-use barrier before the NPU instruction; the barrier's token is forced to 0 after the load because the 4-byte global it loads sits in `.sbss`, which the template's crt0 does not clear). Every driver checks the hardware rules and returns false so the caller can run its CPU path instead.
* CPU changes for cache maintenance (no new ports, the NPU has no connection to the D-cache): `dcache_pro.v`, the existing `fence.i` clean walk also invalidates the sets it leaves clean; `Control.v`, `fence.i` with imm = 1 runs only that D-cache walk, without the I-cache invalidate (plain `fence.i` is unchanged).
* Fast int8 CPU kernels: `Platform/sw/project/fast_ops.{h,cc}` for ADD / SUB / MUL / SQUARED_DIFFERENCE / MEAN / SOFTMAX / TRANSPOSE / RESHAPE copy. **Bit-exact** with the TFLM reference (strided broadcast walks, 256-entry tables built from the reference arithmetic, monotone step tables for requantization, word-wise sums/copies). On the host simulator every call is compared byte-for-byte with the reference kernel (`host_sim`, `-DFAST_OPS_SELFTEST=1`, real + random inputs).
* Last-layer [CLS] skipping (TA rulings: only query row 0 of the last layer is needed; K / V stay full): `Platform/sw/project/cls_skip.{h,cc}`.
  * **Setup-time preprocessing (not timed):** `cls_skip::Plan()` runs once, right after `AllocateTensors()` in `Platform/sw/app/tflm_runner.cc`. It reads the model graph, checks that the final `STRIDED_SLICE` selects row 0, and propagates "only row 0 is needed" backwards; an op is limited only if every consumer of its output needs row 0 only. No op index is hard-coded, and the model file is unchanged.
  * Each affected kernel opens a `cls_skip::NodeScope` with its output tensor index, which tells the fast paths whether this node is limited. No TFLM framework file (e.g. `micro_graph.cc`) is modified.
  * At run time the limited ops (last layer: Q projection, QK^T, scale/mask/Softmax, PV, output projection, both LayerNorms, FFN) compute only row 0; their other rows are never read.
* Modified TFLM files:
  * `tflite-micro/` is identical to the template. Every modified file is a copy in `Platform/sw/tflm_patches/` under the same relative path, which `Platform/sw/Makefile` copies over the TFLM sources at build time. Paths below are relative to `Platform/sw/tflm_patches/tensorflow/lite/`.
  * `kernels/internal/reference/fully_connected.h` (adds `FullyConnectedInt8Npu`; row-0-only and large single-row GEMVs also go to the NPU)
  * `kernels/internal/reference/batch_matmul.h` (int8 path on the NPU; row-0-only)
  * `micro/kernels/fully_connected.cc` (routes the int8 case to `FullyConnectedInt8Npu`; the stock int8 kernel lives in `integer_ops/fully_connected.h`)
  * `micro/kernels/{add, sub, mul_common, squared_difference, reduce_common, softmax}.cc` (int8 case calls `fast_ops`, which uses the NPU engines when the hardware rules hold and falls back to the reference kernel when a shape is not covered; each opens a `cls_skip::NodeScope`)
  * `micro/kernels/{elementwise, tanh}.cc` (int8 RSQRT / TANH as 256-entry tables), `gather.cc` (whole-row copies on the NPU copy engine), `{transpose, batch_matmul}.cc` (fast int8 transposes)
  * `micro/kernels/reshape.cc` (no copy when the plan and a run-time overlap check show input and output can share a buffer, otherwise `fast_ops::CopyBytes`)
  * **Prepare-time preprocessing (not timed):** `micro/kernels/{add_common, sub_common, mul_common, squared_difference, softmax_common, reduce_common, elementwise, tanh}.cc` build their lookup tables in `Prepare`, from quantization parameters and constant tensors only (never from input data).
* Constant attention scale (TA rulings #1 and #2), also in `cls_skip`: `Plan()` evaluates each attention scale `MUL` for all 256 int8 inputs with the node's own quantization parameters; if the output is always the same (6 of the 8 layers) and the mask is broadcast along the query axis, every query row and head of the softmax is identical. Then Q K^T and the ops that only feed it (Q / K `FULLY_CONNECTED`, `RESHAPE`, `TRANSPOSE`) are skipped, scale / mask / softmax / PV compute row 0 of each head, and the output projection computes row 0 and copies it to all rows before the residual `ADD`. Byte-identical hidden states on the host for the public inputs and for random inputs with mask lengths 1 to 125.
* `Platform/sw/main.cc` zeroes `[__bss_end, _end)` at the start of `main()`: `runtime/crt0.s` does not clear `.sbss`, where newlib keeps `__malloc_top_pad`, and a garbage value there breaks `printf("%f")`.
* Outside TFLM: `Platform/sw/app/tflm_runner.cc` calls `cls_skip::Plan(model)` once after `AllocateTensors()` (before the timed region).
* No model / memory-layout / AXI interface change (the NPU's existing `M_AXI_WSTRB` port is now driven by the GEMM and softmax engines' byte strobes instead of a constant). `host_sim/` is a development-only simulator and is not used by `make prog` / `make run`. `Platform/sw/project/op_profiler.{h,cc}` is an opt-in profiler (`-DNPU_OP_PROFILE=1`), off in the default build.
