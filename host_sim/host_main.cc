// Host-side driver: runs the BERT-Medium TFLM model natively and verifies
// against the same golden outputs used on the board.
//   ./bert_host [samples...]   e.g. ./bert_host 0      (default: all 5)
//   ./bert_host --ops          print operator list, shapes and MAC counts
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

#include "model_data.h"
#include "model_io.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

extern void reset_profile_state();
extern void print_profile_summary();
extern "C" void npu_model_report();
#include "fast_ops.h"
#include "cls_skip.h"

alignas(16) static uint8_t tensor_arena[TENSOR_ARENA_SIZE];

// Per-op-type host wall-clock profiler (relative ranking only; x86 timing is
// NOT representative of rv32im cycles, especially for MAC-heavy loops).
#include <map>
#include <string>
#include "tensorflow/lite/micro/micro_profiler_interface.h"
class HostProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override {
    tag_ = tag; t0_ = std::chrono::steady_clock::now(); return 0;
  }
  void EndEvent(uint32_t) override {
    auto& e = acc_[tag_];
    e.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    e.second++;
  }
  void Report() {
    double tot = 0; for (auto& kv : acc_) tot += kv.second.first;
    printf("\n%-22s %8s %10s %7s\n", "op", "calls", "host_ms", "share");
    for (auto& kv : acc_)
      printf("%-22s %8d %10.2f %6.1f%%\n", kv.first.c_str(), kv.second.second,
             kv.second.first * 1e3, 100 * kv.second.first / tot);
  }
 private:
  std::string tag_;
  std::chrono::steady_clock::time_point t0_;
  std::map<std::string, std::pair<double, int>> acc_;
};
static HostProfiler g_prof;

static void dump_ops(const tflite::Model* model) {
  auto* sg = model->subgraphs()->Get(0);
  auto* tensors = sg->tensors();
  auto* codes = model->operator_codes();
  double total_fc = 0, total_bmm = 0;
  for (unsigned i = 0; i < sg->operators()->size(); ++i) {
    auto* op = sg->operators()->Get(i);
    auto* code = codes->Get(op->opcode_index());
    int bc = code->builtin_code();
    if (bc < code->deprecated_builtin_code()) bc = code->deprecated_builtin_code();
    printf("%4u %-20s", i, tflite::EnumNameBuiltinOperator((tflite::BuiltinOperator)bc));
    for (unsigned j = 0; j < op->inputs()->size(); ++j) {
      int t = op->inputs()->Get(j);
      if (t < 0) { printf(" [-]"); continue; }
      auto* tt = tensors->Get(t);
      printf(" %s[", tflite::EnumNameTensorType(tt->type()));
      if (tt->shape()) for (unsigned k = 0; k < tt->shape()->size(); ++k)
        printf("%s%d", k ? "x" : "", tt->shape()->Get(k));
      printf("]");
    }
    auto* ot = tensors->Get(op->outputs()->Get(0));
    printf(" -> %s[", tflite::EnumNameTensorType(ot->type()));
    long out_elems = 1;
    if (ot->shape()) for (unsigned k = 0; k < ot->shape()->size(); ++k) {
      printf("%s%d", k ? "x" : "", ot->shape()->Get(k)); out_elems *= ot->shape()->Get(k);
    }
    printf("]");
    if (bc == tflite::BuiltinOperator_FULLY_CONNECTED) {
      auto* w = tensors->Get(op->inputs()->Get(1));
      double macs = (double)out_elems * w->shape()->Get(1);
      total_fc += macs; printf("  MACs=%.1fM", macs / 1e6);
    } else if (bc == tflite::BuiltinOperator_BATCH_MATMUL) {
      auto* a = tensors->Get(op->inputs()->Get(0));
      int ks = a->shape()->size();
      auto* opt = op->builtin_options_as_BatchMatMulOptions();
      int K = (opt && opt->adj_x()) ? a->shape()->Get(ks - 2) : a->shape()->Get(ks - 1);
      double macs = (double)out_elems * K;
      total_bmm += macs; printf("  MACs=%.1fM adj_x=%d adj_y=%d", macs / 1e6,
                                opt ? opt->adj_x() : 0, opt ? opt->adj_y() : 0);
    }
    printf("\n");
  }
  printf("\nTotal FULLY_CONNECTED MACs: %.1fM\nTotal BATCH_MATMUL MACs:    %.1fM\n",
         total_fc / 1e6, total_bmm / 1e6);
}

// --dump: print an FNV-1a hash of every full ADD output (cls_skip.h).
static bool g_dump = false;
namespace cls_skip {
void HostDebugTensor(int tensor, const void* data, int bytes) {
  if (!g_dump) return;
  uint64_t h = 1469598103934665603ull;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (int i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }
  printf("dump t%d n%d %016llx\n", tensor, bytes, (unsigned long long)h);
}
}  // namespace cls_skip

int main(int argc, char** argv) {
  const tflite::Model* model = tflite::GetModel(g_model);
  if (argc > 1 && !strcmp(argv[1], "--ops")) { dump_ops(model); return 0; }

  bool prof = false;
  if (argc > 1 && !strcmp(argv[1], "--prof")) { prof = true; --argc; ++argv; }
  // --no-skip: disable last-layer [CLS]-row skipping (for A/B comparison).
  if (argc > 1 && !strcmp(argv[1], "--no-skip")) { cls_skip::SetEnabled(false); --argc; ++argv; }
  // --no-attn: disable the constant-scale attention path (A/B comparison).
  if (argc > 1 && !strcmp(argv[1], "--no-attn")) { cls_skip::SetAttnEnabled(false); --argc; ++argv; }
  if (argc > 1 && !strcmp(argv[1], "--dump")) { g_dump = true; --argc; ++argv; }
  bool run[5] = {argc <= 1, argc <= 1, argc <= 1, argc <= 1, argc <= 1};
  for (int i = 1; i < argc; ++i) { int s = atoi(argv[i]); if (s >= 0 && s < 5) run[s] = true; }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, sizeof(tensor_arena),
                                       nullptr, prof ? &g_prof : nullptr);
  if (interpreter.AllocateTensors() != kTfLiteOk) { printf("AllocateTensors failed\n"); return 2; }
  cls_skip::Plan(model);  // as in Platform/sw/app/tflm_runner.cc
  printf("Arena used: %u bytes\n", (unsigned)interpreter.arena_used_bytes());
  printf("cls_skip: %d ops planned row-0-only:", cls_skip::LimitedOps());
  for (int i = 0; i < 1024; ++i) if (cls_skip::IsLimited(i)) printf(" %d", i);
  printf("\n");
  printf("attention: %d blocks use the constant-scale path, %d ops skipped:",
         cls_skip::AttnLayers(), cls_skip::SkippedOps());
  for (int i = 0; i < 1024; ++i) if (cls_skip::IsSkipped(i)) printf(" %d", i);
  printf("\n");

  reset_profile_state();
  for (size_t s = 0; s < model_io_sample_count(); ++s) {
    // Keep the profile's input-ordering counter in sync even for skipped samples.
    model_io_prepare_input(interpreter.input(0), s);
    model_io_prepare_input(interpreter.input(1), s);
    if (!run[s]) continue;
    // AAML_RAND="L:seed": random token ids, attention mask = L ones then zeros
    // (the hidden-test format). Used to compare --no-attn against default.
    if (const char* r = getenv("AAML_RAND")) {
      int L = 125, seed = 1;
      sscanf(r, "%d:%d", &L, &seed);
      uint32_t x = 2463534242u ^ (uint32_t)seed * 2654435761u;
      for (int k = 0; k < 2; ++k) {
        TfLiteTensor* in = interpreter.input(k);
        const bool mask = in->name && strstr(in->name, "attention_mask");
        for (int j = 0; j < 125; ++j) {
          x ^= x << 13; x ^= x >> 17; x ^= x << 5;
          in->data.i32[j] = mask ? (j < L) : (j < L ? (j == 0 ? 101 : 1000 + (int)(x % 29000)) : 0);
        }
      }
      printf("AAML_RAND: L=%d seed=%d\n", L, seed);
    }
    printf("\n===== Test Case %u =====\n", (unsigned)s);
    auto t0 = std::chrono::steady_clock::now();
    if (interpreter.Invoke() != kTfLiteOk) { printf("Invoke failed\n"); return 3; }
    auto t1 = std::chrono::steady_clock::now();
    model_io_verify_output(interpreter.output(0), s);
    {
      const TfLiteTensor* o = interpreter.output(0);
      printf("raw output bytes:");
      for (size_t k = 0; k < o->bytes; ++k) printf(" %d", (int)o->data.int8[k]);
      printf("\n");
    }
    printf("host time: %.2f s\n", std::chrono::duration<double>(t1 - t0).count());
  }
  print_profile_summary();
  if (prof) g_prof.Report();
  npu_model_report();
#if FAST_OPS_SELFTEST
  printf("fast_ops self-test: %u calls matched the reference byte-for-byte\n",
         (unsigned)fast_ops::SelfTestCount());
#endif
  return 0;
}
