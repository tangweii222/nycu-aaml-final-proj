# BERT-Medium NPU — 設計與進度（2026-12-21，Day 2：CPU 端優化完成）

> 給組員討論用。所有數字都附來源：**host** = `host_sim/` x86 功能模擬，**RTL sim** = Verilator testbench，**Vivado** = post-route report，**board** = Arty A7 實測。

## 1. 今日成果一覽

| 項目 | 狀態 | 證據 |
|---|---|---|
| 模型剖析（op 清單、shape、MAC 數） | ✅ | `host_sim/build/bert_host --ops` |
| Host 功能模擬器（x86 跑完整 TFLM + 模型，約 1 s / 筆） | ✅ | 原版 5/5 PASS |
| NPU ISA + C 參考模型 + SW driver | ✅ | `Platform/sw/project/npu_gemm.{h,cc}` |
| FC / BMM kernel 改走 NPU | ✅ | host 5/5 PASS（bit-exact），每筆 176 次 GEMM、0 次 fallback |
| `NPU.v` GEMM engine RTL | ✅ | RTL sim：490 個隨機案例 + 5 種 BERT shape（×4 seeds）全部 PASS，0 個 AXI 協定錯誤 |
| RISC-V firmware 編譯 | ✅ | `make sw_build` 通過 |
| Vivado timing / 資源（65 MHz） | ✅ | WNS +0.360 ns、WHS +0.012 ns，見 §5 |
| 上板（65 MHz） | ✅ | **5/5 PASS**，連跑 3 次結果一致；每筆約 3.52 B cycles（54.2 s），見 §6 |
| Day 2：CPU elementwise 快速路徑 + 最後一層 [CLS] 跳過 | ✅ | board **5/5 PASS**；每筆 **約 0.49 B cycles**（3.52 B → 0.49 B，約 7.2 倍）；host self-test 2240 次呼叫全部逐 byte 等於 reference，見 §6.2 |

## 2. 模型剖析（host，`bert_host --ops` / `--prof`）

* 8 層 encoder，hidden 512，8 heads × 64，FFN 2048，seq 125。
* MAC 數：**FULLY_CONNECTED 3146 M（96%）**、**BATCH_MATMUL 128 M（4%）**。

| 運算 | shape（M×N×K） | 每層次數 |
|---|---|---|
| FC Q/K/V/O | 125×512×512 | 4 |
| FC FFN1 | 125×2048×512 | 1 |
| FC FFN2 | 125×512×2048 | 1 |
| BMM QKᵀ | 8 × (125×125×64) | 1 |
| BMM PV | 8 × (125×64×125) | 1 |

* Host wall-clock 占比（**只能看相對排名**，x86 ≠ rv32im）：FC 86%、BMM 5%、SOFTMAX 3%、ADD 2%、MUL 1%、SUB/MEAN/SQDIFF 合計約 2%。
* ⚠️ **Amdahl**：FC/BMM 加速後，Softmax / LayerNorm（MEAN、SQUARED_DIFFERENCE、RSQRT、MUL、SUB）/ ADD 會變成主要瓶頸。這些 op 在 rv32im 上實際花多少 cycle，**明天要在板上用 perf counter 量**。

## 3. NPU 架構（`Platform/hw/srcs/NPU.v`）

**運算**（完全對應 TFLM per-tensor int8 FC 與 BMM）：

```
acc[m][n] = Σ_k (A[m][k] + a_off) · (B[n][k] + b_off) + bias[n]
C[m][n]   = clamp(MultiplyByQuantizedMultiplier(acc, mult, shift) + out_off, act_min, act_max)
```

* **Dataflow：Output-Stationary 分塊**（Lec 6；沿用 Lab 3/5 Systolic Array 的思路）。
  * **A** 整塊載入 on-chip：M ≤ 128，K ≤ 2048，分成 TM = 4 個 bank，row m 放在 bank m % 4。
  * **B** 以 TN = 8 列為一個 tile 串流進來，**ping-pong 雙緩衝**：算 tile t 的同時，DMA 載入 tile t+1 和它的 bias。
  * **PE 陣列 4×8**，每個 PE 每 cycle 做 4-lane int8 dot（一個 32-bit word），峰值 **128 MAC/cycle**。
  * offset 以 10-bit 先加再乘，不需要 Lab 5 那種 `bias_adj` 代數展開。
  * **硬體 Requant**：完整實作 gemmlowp double-rounding（SRDHM + RoundingDivideByPOT），與 TFLM bit-exact，CPU 不需要碰 int32。
  * 輸出每列 TN = 8 bytes，用一個 2-beat AXI burst 寫回。
* **AXI DMA**：burst ≤ 64 beats、不跨 4 KiB 邊界，沿用 Lab 5 的切段規則。
* **SW 介面**：CUSTOM-0，funct3 = 3，funct7 0–6 設定暫存器，7 = RUN。RUN 會阻塞，直到 C 寫進 DDR。
* **Cache coherence 用軟體處理**：A / B 做 `cbo.clean`，C 做 `cbo.flush`；FC 權重在 `.rodata`，永遠不會是 dirty，所以略過。另外加了 load-use barrier，確保 flush 完成後 RUN 才進 EX（template 沒有 Lab 5 的 NPU admission gate）。
* **對齊規則**（driver 會自動處理）：K、lda、ldb 要是 4 的倍數，C / ldc / N 要是 8 的倍數。不符合時 driver 先複製到 scratch 並補齊。例如 attention 的 K = 125、N = 125：A 補 `-a_off`，使補上的部分乘積為 0。

## 4. 驗證

1. **Host（bit-exact）**：C model 和 RTL 共用 `host_sim/npu_ref.h`，整個模型 5/5 PASS，輸出與 golden 一致。
   ```bash
   cd host_sim && make -j && ./build/bert_host          # 5 筆約 6 s
   ./build/bert_host --ops | --prof                     # op 清單 / 耗時占比
   ```
2. **RTL**：Verilator testbench（`host_sim/rtl_tb/`）含 AXI slave model，READY/VALID 隨機延遲 30%。
   * 隨機 M、N、K、lda/ldb/ldc、offset、shift、bias、4 KiB 相位：seed 1/7/42/1234 共 **490 個隨機案例 + 20 次 BERT shape 全部 PASS**。
   * 同時檢查 C 以外的記憶體沒有被寫到、burst 不跨 4 KiB、WLAST 正確。
   ```bash
   cd host_sim/rtl_tb && make && ./obj_dir/VNPU <seed> <cases>
   ```

## 5. 效能（RTL sim，無 stall 的 AXI model；DDR 延遲比實際樂觀）

| shape | cycles | MAC/cycle |
|---|---:|---:|
| FC 125×512×512 | 282 K | 116 |
| FC 125×2048×512 | 1,069 K | 123 |
| FC 125×512×2048 | 1,129 K | 116 |
| BMM QKᵀ（單 head，N 補到 128） | 21.6 K | 47 |
| BMM PV（單 head，K 補到 128） | 14.8 K | 69 |

* **NPU 部分估計**：每筆約 26.6 M（FC）+ 2.3 M（BMM），≈ **29 M cycles ≈ 0.45 s @ 65 MHz**。
  * 原本純 SW 約 52.6 B cycles，其中大部分是 FC。
  * 另外還有 driver 的補齊複製和 cache walk，估計約 10 M+ cycles，待板上量測。
* **Vivado post-route（65 MHz，`Platform/build/reports/`）**：timing **MET**，WNS = +0.360 ns、WHS = +0.012 ns。
  * NPU：LUT 20,023、FF 7,537、RAMB36 72、DSP 7。乘法器幾乎都被合成成 LUT。
  * 全 SoC：LUT 48,602 / 63,400（76.7%），BRAM 91 / 135（67.4%）。
  * ⚠️ LUT 剩約 23%。若要把 TN 加大到 16，要讓乘法器改用 DSP（目前 240 個只用了 7 個），例如加上 `(* use_dsp = "yes" *)`，或把兩個 int8 乘法 pack 進同一個 DSP。

## 6. 上板結果（board，65 MHz）

* **正確性**：5/5 PASS。正式 build 連跑 2 次，5 筆總 cycles 分別是 17,599,238,459 和 17,599,222,240，只差 0.0001%。另外用 `-falign-functions=64` 把整個 `.text` 大幅移位再跑，也是 5/5 PASS，所以主路徑對 code layout 不敏感。
* **總時間**：5 筆總共 17.60 B cycles，也就是 270.8 s。原本純 SW 每筆約 52.6 B cycles，現在每筆約 3.52 B，大約快了 15 倍。
* **每個 op 的 cycle 分布**（`-DNPU_OP_PROFILE=1`，5 筆合計 17.64 B cycles）：

| Op | calls | cycles | 占比 |
|---|---:|---:|---:|
| SOFTMAX | 40 | 4.83 B | **27.3%** |
| ADD | 335 | 4.30 B | **24.3%** |
| MUL | 300 | 2.89 B | **16.3%** |
| MEAN | 170 | 1.98 B | 11.2% |
| SUB | 90 | 1.47 B | 8.3% |
| SQUARED_DIFFERENCE | 85 | 1.45 B | 8.2% |
| BATCH_MATMUL（NPU） | 80 | 0.30 B | 1.6% |
| FULLY_CONNECTED（NPU） | 250 | 0.19 B | 1.0% |
| TRANSPOSE | 160 | 0.16 B | 0.8% |
| 其他（RESHAPE、RSQRT、GATHER…） | — | < 0.1 B | < 0.5% |

* **結論**：NPU 那一段（FC + BMM）只剩 2.6%。**97% 的時間都花在 CPU 上的 elementwise op**。
  * LayerNorm 在模型裡被拆成 MEAN → SQUARED_DIFFERENCE → MEAN → ADD(eps) → RSQRT → MUL → MUL → SUB → ADD。全部是 `[1x125x512]` 的 int8 broadcast 運算（`host_sim/build/bert_host --ops`）。
  * Softmax 每次呼叫約 120 M cycles，處理 8×125×125 個元素，平均每個元素約 960 cycles。
  * 實測 FC 每筆約 37.6 M cycles，跟 RTL sim 的估計（約 29 M）接近，所以真實 DDR 延遲沒有造成明顯影響。
* ⚠️ **踩雷**：`runtime/linker.ld` 沒有 `KEEP(.init_array)`，所以有 vtable 的 C++ 全域物件**不會被建構**（vptr = 0，第一次 virtual call 就跳到位址 0，程式卡死）。profiler 因此改成 stack 物件（`Platform/sw/project/op_profiler.h`）。**以後所有 global 物件都只能用 POD。**

### 6.2 Day 2：CPU 端優化（board，65 MHz，`-DNPU_OP_PROFILE=1`，每筆平均）

每一步都先在 host 驗證：最終輸出 bytes 跟原版相同，self-test 2240 次呼叫全部 bit-exact（`host_sim`，`-DFAST_OPS_SELFTEST=1`）。之後才上板，而且每一步上板都是 5/5 PASS。

| 版本 | 每筆 cycles | 主要變化 |
|---|---:|---|
| Day 1（NPU only） | 3.52 B | — |
| `fast_ops` v1：strided broadcast walk + 256-entry tables | 1.012 B | SOFTMAX 4.83 B → 0.40 B（5 筆合計） |
| 去掉 assert，`Srdhm`/`Requant` 改成無分支的 exact 改寫 | 0.736 B | MUL 減半 |
| `.sbss` 修正之後 [CLS] 跳過才生效，TRANSPOSE 改成連續段複製 | 0.590 B | 最後一層的 32 個 op 只算 row 0 |
| dense op 用單調 step table 做 requant，mask 改用 col-LUT | 0.547 B | ADD/SUB/MUL −10% |
| dense row kernel（獨立 noinline），softmax 依 `d` memo | 0.509 B | SOFTMAX −26% |
| MEAN 改用 word 加總，BMM 的 V 轉置改用專用函式 | 0.503 B | MEAN −28% |
| 查表迴圈改用 word I/O，pooler FC 改走 NPU | **0.487 B** | pooler 3.9 M → 0.13 M |

**正式 build**（預設 `make sw_build`，不開 profiler）：連跑兩次都是 **5/5 PASS**，5 筆合計分別是 2,429,885,341 和 2,429,884,164 cycles，也就是 **37.38 s**（Day 1 是 270.8 s）。

最終的 op 分布（profile build，5 筆合計 2.437 B cycles）：ADD 27.4%、MUL 20.5%、BMM 11.1%、SOFTMAX 10.3%、SUB 9.7%、FC 6.5%、SQDIFF 4.9%、MEAN 3.4%、TRANSPOSE 2.9%、RESHAPE 2.3%。

**做法摘要**（`Platform/sw/project/fast_ops.cc`、`cls_skip.cc`）：
* **Exact 改寫**：`gemmlowp::SaturatingRoundingDoublingHighMul(a, b)` 在 `b ≥ 0` 時等於 `(a·b + 2^30) >> 31`（證明寫在程式註解裡），`RoundingDivideByPOT` 改成無分支寫法。在 host 上用 400 萬組 (a, b) 對照 gemmlowp，全部一致。
* **Table 化**：結果只跟一個 int8 有關的地方都建 256-entry table：每個 input 的 rescale、softmax 的 `exp(-d)`、scalar 運算元、row scalar（例如 `x - mean[r]`、`rsqrt[r]·gamma`），以及 distinct 值很少的 broadcast 向量（attention mask 只有兩種值）。表都是用 reference 的同一個函式算出來的，所以結果不變。
* **單調 step table**：requant 後的 `g(raw)` 對 raw 單調不減，把 raw 範圍切成 4096 個 bucket，bucket 兩端值相同就直接查表，跨越輸出邊界的 bucket 才用 exact 公式重算。這個 table 只值得用在 dense 的 full×full op，因為每次建表要做 4097 次 exact eval。
* **[CLS] 跳過**：`cls_skip::Plan()` 在 `AllocateTensors()` 裡從 `STRIDED_SLICE` 往回推，看每個 op 是否只有 row 0 會被用到（不寫死任何 op 編號）。最後推出 32 個 op（Q 投影、QK^T、scale/mask/softmax、PV、O 投影、兩個 LN、FFN）。K 和 V 仍然整個計算。

**踩雷 / 量測心得**：
* ⚠️ **`.sbss` 不會被清零**：template 的 `crt0.s`/`linker.ld` 只清 `.bss .bss.*`。RISC-V GCC 會把 ≤ 8 byte 的 global 放進 `.sbss`，開機時是上一次留在 DDR 的殘值。`cls_skip` 一開始就是因為這樣在板子上沒有生效（host 上正常）。解法是把狀態包進一個大於 8 byte 的 struct（`cls_skip::State`），並用 `static_assert` 確保大小。linker script 沒有動。
* ⚠️ **增量 build 不會重新同步 `tflite-micro/`**（`tflm_patches/` 會）。改了 `tflite-micro/` 底下的檔案之後，要先 `rm -rf build/<dir>` 再 build。
* RESHAPE（64 KB memcpy）不論用 byte copy 還是 word copy，都是約 5.6 cycles/byte，代表它完全受記憶體頻寬限制。
* word I/O 只對純查表迴圈有幫助（約 −20%）；用在 dense step 迴圈和 softmax 反而變慢，所以那兩個保留 byte 存取。另外 code layout 會讓沒改到的 op 也有 ±20% 的波動（MEAN 就曾經這樣），所以每次改動都要看完整的 per-op 表再下結論。

## 7. 下一步優化（供分工討論）

Day 1 列的大項（Softmax、LN 鏈、[CLS] 跳過）都已經做完，見 §6.2。以下是剩下的方向：

| 方向 | 預期效益 | 難度 | 依據 |
|---|---|---|---|
| 時脈往上試（70 / 75 MHz） | 全部線性變快 | 低（看 slack） | 規格允許 5 MHz 為單位 |
| BMM driver：QK^T 不再把 B 複製來補 3 個 row（N=125→128），直接讓 NPU 多讀 | BMM 占 11%，其中有一部分是複製 | 中 | `npu_gemm.cc` |
| LN 鏈融合，逐 row 執行（中間結果都留在 cache） | 只省記憶體流量，估計 ≤ 4% | 中高 | 助教允許 kernel fusion |
| A 載入與上一個 GEMM 重疊、加大 TN | NPU 計算本身只占一小部分 | 中高 | Lec 6 |

## 8. 修改的檔案（README 要給助教看）

* `Platform/hw/srcs/NPU.v`：GEMM engine，**必改**。
* `tflite-micro/.../reference/fully_connected.h`：新增 `FullyConnectedInt8Npu`，**必改**。
* `tflite-micro/.../reference/batch_matmul.h`：int8 走 NPU，**必改**。
* `tflite-micro/.../micro/kernels/fully_connected.cc`：int8 路由到 NPU 版本。屬於「與模型相關的 TFLM op 檔」；原 reference 版本在 `integer_ops/` 下，不在必改清單內，所以需要這行路由。
* `Platform/sw/project/npu_gemm.{h,cc}`：新增的 driver。
* `Platform/sw/project/fast_ops.{h,cc}`、`cls_skip.{h,cc}`：Day 2 的 CPU 快速路徑和 [CLS] 跳過。
* `tflite-micro/.../micro/kernels/{add,sub,mul_common,squared_difference,reduce_common,softmax,elementwise,reshape}.cc`、`micro/micro_graph.cc`、`Platform/sw/tflm_patches/.../{transpose,batch_matmul}.cc`：hook 進 `fast_ops` / `cls_skip`（完整清單見 README）。
* `host_sim/`：開發用模擬器，不影響 `make prog` / `make run`。
