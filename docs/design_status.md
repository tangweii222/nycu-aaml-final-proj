# BERT-Medium NPU — 設計與進度（2026-12-20，Day 1，已上板）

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

## 7. 下一步優化（供分工討論）

| 方向 | 預期效益 | 難度 | 依據 |
|---|---|---|---|
| **Softmax**：exp 改查 LUT（int8 輸入，`x - max` 只有 256 種值，表可以在 Prepare 建好，Prepare 不算進計時） | 27% 的大頭，有機會快好幾倍 | 中 | Lec 7 量化 |
| **LayerNorm 鏈 / ADD / MUL / SUB / MEAN / SQDIFF**：去掉 6D broadcast slow path，改寫 `[125x512]` 專用的快速路徑，或直接融合成一個 LayerNorm kernel（需 bit-exact） | 合計約 68% | 中 | Lab 4 elementwise、助教允許 kernel fusion |
| 動態跳過：最後一層只算 `[CLS]` row（含 attention 的 query row 0） | 最後一層的 elementwise 和 softmax 幾乎全省，約占總時間的 1/8 | 低 | 助教核准 #3、#4 |
| BMM 去掉 SW 補齊複製（HW 支援非對齊 row、byte-strobe 寫回） | 實測 BMM 占 1.6%，收益小 | 中 | — |
| A 載入與上一個 GEMM 重疊、加大 TN（16） | NPU 只占 2.6%，**暫不值得做** | 中高 | Lec 6 |
| 時脈往上試（70 / 75 MHz） | 全部線性變快 | 低（看 slack） | 規格允許 5 MHz 為單位 |

## 8. 修改的檔案（README 要給助教看）

* `Platform/hw/srcs/NPU.v`：GEMM engine，**必改**。
* `tflite-micro/.../reference/fully_connected.h`：新增 `FullyConnectedInt8Npu`，**必改**。
* `tflite-micro/.../reference/batch_matmul.h`：int8 走 NPU，**必改**。
* `tflite-micro/.../micro/kernels/fully_connected.cc`：int8 路由到 NPU 版本。屬於「與模型相關的 TFLM op 檔」；原 reference 版本在 `integer_ops/` 下，不在必改清單內，所以需要這行路由。
* `Platform/sw/project/npu_gemm.{h,cc}`：新增的 driver。
* `host_sim/`：開發用模擬器，不影響 `make prog` / `make run`。
