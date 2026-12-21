# Host (x86) functional simulator for the BERT-Medium TFLM firmware.
# Builds the SAME TFLM sources (tflite-micro + Platform/sw/tflm_patches) and
# app/profile code natively, mapping CUSTOM-0 instructions to a C model of the
# NPU (npu_model.cc). Used to check bit-exactness against golden outputs in
# minutes instead of ~67 min on the board. Not part of `make prog/run`.
ROOT     := $(abspath ..)
SW       := $(ROOT)/Platform/sw
BUILD    := $(abspath build)
SRC      := $(BUILD)/src
OBJ      := $(BUILD)/obj
CXX      ?= g++
CC       ?= gcc
OPT      ?= -O2
DEFS     := -DTFLM_MODEL_ENABLED=1 -DMODEL_NAME=\"bert_medium_int8.tflite\" \
            -DTENSOR_ARENA_SIZE=8000000 -DCFU_SOFTWARE_DEFINED -DHOST_SIM=1 -DFAST_OPS_SELFTEST=1 $(EXTRA_DEFS)
INC      := -I$(SW)/app -I$(SW)/project -I$(SW)/models -I$(BUILD)/gen -I$(SRC) \
            -I$(SRC)/third_party/flatbuffers/include -I$(SRC)/third_party/gemmlowp \
            -I$(SRC)/third_party/ruy
CXXFLAGS := $(OPT) -g -std=c++17 -fno-rtti -fno-exceptions -fpermissive -w $(DEFS) $(INC) -MMD -MP
CFLAGS   := $(OPT) -g $(DEFS) $(INC) -MMD -MP

.DEFAULT_GOAL := all
$(shell mkdir -p $(BUILD))

# Re-sync sources every build so edits to tflite-micro/ and tflm_patches/ are picked up.
sync:
	@mkdir -p $(SRC) $(BUILD)/gen
	@rsync -a --checksum $(ROOT)/tflite-micro/tensorflow $(ROOT)/tflite-micro/third_party $(SRC)/
	@rsync -a --checksum $(SW)/tflm_patches/ $(SRC)/
	@perl -pi -e 's/AddEthosU/ \/\/ AddEthosU/g; s/AddAudio_Spectrogram/ \/\/ AddAudio_Spectrogram/g; s/AddMFCC/ \/\/ AddMFCC/g' $(SRC)/tensorflow/lite/micro/all_ops_resolver.cc
	@printf '#pragma once\n#include <stdint.h>\nextern "C" const uint8_t g_model[];\nextern "C" const int g_model_len;\n' > $(BUILD)/gen/model_data.h

TFLM_SRCS = $(shell find $(SRC)/tensorflow -name '*.cc' | grep -vE '_test.cc|_test_common.cc|test_data|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|/xtensa/|/cmsis_nn/|/ceva/|/riscv_vector/|/testing/|/python/|/integration_tests/|/hexagon/|/benchmarks/') \
            $(SRC)/third_party/fft2d/fft4g.c
TFLM_OBJS = $(patsubst $(SRC)/%,$(OBJ)/%.o,$(TFLM_SRCS))
APP_SRCS  = $(SW)/app/model_io.cc $(SW)/project/tflm_ops.cc $(SW)/models/bert_stream_fe_profile.cc \
            $(SW)/project/npu_gemm.cc $(SW)/project/npu_ew.cc $(SW)/project/npu_cp.cc $(SW)/project/npu_sm.cc $(SW)/project/fast_ops.cc $(SW)/project/cls_skip.cc host_main.cc npu_model.cc model_blob.S
APP_OBJS  = $(patsubst %,$(OBJ)/app/%.o,$(notdir $(APP_SRCS)))

all: sync
	@$(MAKE) --no-print-directory bin

bin: $(BUILD)/bert_host

$(BUILD)/bert_host: $(TFLM_OBJS) $(APP_OBJS)
	@$(CXX) -o $@ $^ -lm && echo "linked $@"

$(OBJ)/%.cc.o: $(SRC)/%.cc
	@mkdir -p $(dir $@); $(CXX) $(CXXFLAGS) -c $< -o $@
$(OBJ)/%.c.o: $(SRC)/%.c
	@mkdir -p $(dir $@); $(CC) $(CFLAGS) -c $< -o $@

vpath %.cc $(SW)/app $(SW)/project $(SW)/models .
vpath %.S .
$(OBJ)/app/%.cc.o: %.cc
	@mkdir -p $(dir $@); $(CXX) $(CXXFLAGS) -c $< -o $@
$(OBJ)/app/model_blob.S.o: model_blob.S $(SW)/models/bert_medium_int8.tflite
	@mkdir -p $(dir $@); $(CC) -c -DMODEL_PATH=\"$(SW)/models/bert_medium_int8.tflite\" $< -o $@

-include $(shell find $(OBJ) -name '*.d' 2>/dev/null)
.PHONY: all bin sync clean
clean:
	rm -rf $(BUILD)
