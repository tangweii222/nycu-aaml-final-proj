# BERT-Medium NPU 後續最佳化方向

2026/12/21 更新，對應 `main` 的 `7d49b25`。**下一步先在 Host 驗證可動態判斷的 Attention 簡化，保留 70 MHz 作為上板比較基準。** 下列實驗使用原始 `bert_medium_int8.tflite`。五筆低於 1 秒是探索目標，尚無可核對的他組測量條件，也不是 TA 公布的硬體門檻。

## 目前進度與效能預算

| 版本 | 五筆正式 build cycles | 五筆時間 | WNS / WHS | Golden |
| --- | ---: | ---: | ---: | ---: |
| `a83c7ab`，65 MHz，含 posted writes、strided copy | 509,354,467 | 7.836 s | +0.175 / +0.014 ns | 5/5 |
| `7d49b25`，70 MHz，含 CPU 與 NPU timing 修正 | 512,170,529 | 7.317 s | +0.019 / +0.016 ns | 5/5 |
| `893abe0`，Attention 等價簡化 + MEAN RUN_SUM | 393,441,466 | 5.621 s | +0.023 / +0.006 ns | 5/5 |
| Day 6（2026/12/22，`6830ebc` 的中間版本），EW 2-lane、GEMM TN = 13、D-cache-only fence、table 不複製、table 改在 Prepare 建 | 153,452,947 | 2.192 s | +0.022 / +0.017 ns | 5/5 |
| Day 6 晚（`6830ebc`），CPU 端固定成本：MEAN 門檻表、Prepare 建 LUT、reciprocal、RESHAPE 不複製、常數層 head merge 只搬第 0 列 | **139,589,295** | **1.994 s** | +0.022 / +0.017 ns | 5/5 |

> **2026/12/22**：Day 6 的做法與逐步數據見 [design_status.md §3.8、§6.10](design_status.md)。目標 2 s（≤ 140.0 M cycles）已達成（1.994 s，見 design_status §3.9）。GEMM 已達峰值的 94%，下一個大項是 LayerNorm 融合（估計約 −30 M），見 design_status §7。本文以下的 Attention、MEAN、TN 段落是 Day 5 以前寫的；其中 Attention 簡化與 MEAN 已完成，PE 陣列已從 4 × 8 加大到 4 × 13。

數據見 [design_status.md §3.5、§6.5–6.6](design_status.md)。秒數以 `total_cycles / PLATFORM_CLOCK_HZ` 計算，70 MHz 版精確值約 7.31672 s。平台列印的 7,316 ms 取整至毫秒。計時範圍見 [tflm_run_inference()](../Platform/sw/app/tflm_runner.cc)，只含五次 `Invoke()`，不含 `AllocateTensors()` 與 `cls_skip::Plan()`。

* **1 秒預算**為 70 M cycles，需比目前少約 86.3%。假設 cycles 不變，75 MHz 仍需 6.83 s。
* **GEMM 下限**來自 [NPU.v](../Platform/hw/srcs/NPU.v) 的 4 × 8 PE、每 PE 4 MAC/cycle。五筆 Host 計數為 14.6653 G MAC，假設 100% 利用率、沒有任何額外開銷，光 GEMM 就要 114.57 M cycles，約 1.64 s @70 MHz。即使完成下方 Attention 實驗，11.6504 G MAC 仍要 91.02 M cycles，約 1.30 s。要挑戰 1 秒，還得減少有效 MAC 或提高每 cycle 吞吐量。
* **頻寬檢查**：模型的 FC INT8 權重共 25,428,992 bytes。若每筆完整讀一次，32-bit AXI 每 cycle 讀 4 bytes，五筆理想讀取時間約 0.454 s @70 MHz。DMA 與 compute 可以重疊，兩個下限不可直接相加。跳過 FC 後需重算流量。

## 1. 先做 Attention 等價簡化

### 既有證據

在 `a83c7ab` 的隔離 Host 副本關閉末層 CLS skip，對每層 QKᵀ 輸出注入全部 256 個 INT8 值，通過原模型的 scale `MUL`。層號從 1 起算，op index 從 0 起算，僅供重現時定位。

| Encoder | Scale MUL op index | 256 種輸入對應的輸出 | 處理方式 |
| --- | --- | --- | --- |
| 1、3、4、6、7、8 | 24、108、150、234、276、318 | 全為 127 | 檢查是否可略過 Q、K 與 QKᵀ |
| 2、5 | 66、192 | 分別為 125–127、126–127 | 保留原始計算 |

在這六層，公開測資的有效 Softmax rows 均為常數 `-126`。隔離實驗直接代入這個觀察值、保留完整 V、只算一列 PV 和 Output Projection 再 broadcast。結果如下：

| 五筆 Host 統計 | 已含 CLS skip 的原版 | 探索性實驗 |
| --- | ---: | ---: |
| NPU GEMM 呼叫 | 885 | 585 |
| NPU GEMM MAC | 14.6653 G | 11.6504 G（少 20.56%） |
| 公開 Golden | 5/5 | 5/5，輸出逐 byte 相同 |
| 額外隨機 token，mask 有效長度 1、2、63、124、125 | 參考輸出 | 5/5 逐 byte 相同 |

這是 Host 可行性實驗，未合併，也未量測板上加速比。原版命令不會自動重現實驗分支。**正式實作須從模型參數與當次輸入判定，不可寫死層號、op index、測資或 `-126`。**

### 建議拆成三步，每步獨立 A/B

1. **判斷能否略過 Q/K**。從 [cls_skip::Plan()](../Platform/sw/project/cls_skip.cc) 的 graph 分析延伸。確認 scale 是常數 scalar，對 `q = -128…127` 套用該節點完整 TFLM INT8 MUL，包括 offset、multiplier、shift、rounding 與 clamp。僅在輸出集合大小為 1，且被略過的節點沒有其他需要其結果的 consumer 時啟用。先保留原始 mask、ADD、Softmax，驗證結果，再縮減 row 數。
2. **重用 P 與 PV**。確認 mask、broadcast 與後續運算沿 query 軸相同，或在執行期逐 byte 確認同一 head 的 P rows 相同。每個 head 只算一列 P 和 PV，V 仍讀全部 125 列。即使每個 head 內各列相同，不同 head 的結果也要分開保存。
3. **縮減 Output Projection**。確認合併 heads 後各列相同，FC_O 算一列後 broadcast。遇到 Residual ADD 就停止傳播，因為各 token 的 residual 不同。任一條件無法證明時回退到原始路徑。和既有 CLS skip 共用時，避免讀到未產生的 row。

**不能直接裁掉 padding**。例如第一層公開樣本的 padding 位置也得到 `P = -126`，而 `zero_point = -128`，因此仍會貢獻 PV。只看 `attention_mask` 的連續 1 長度不足以證明裁切等價。

## 2. 重量測 MEAN、LayerNorm 與 V transpose

[§6.5 的 65 MHz profile](design_status.md) 為 512.0 M cycles，其中 FC 28.7%、MEAN 16.4%（83.8 M）、ADD 13.8%、BMM 11.2%、MUL 10.4%、Softmax 6.5%。這是舊版 profiling build。先在 70 MHz 分別量原版與 Attention 簡化版，再選最大剩餘成本。

* **MEAN**：在 [MeanInt8Impl()](../Platform/sw/project/fast_ops.cc) 分開量 `RowSum` 與 float 除法、縮放、rounding。若後者較慢，先試每組量化參數的 exact LUT。深度 512 的 INT8 row sum 只會落在 `[-65536, 65024]`，可在 Host 窮舉驗證所有結果。完整表每組約 128 KiB，建表時間、容量和 cache miss 都要評估。若讀取與加總較慢，再試 EW row reduction。
* **LayerNorm fusion**：先以一列 512 bytes 做原型，保留中間 quantization、rounding、clamp 的順序。用 local buffer 降低 DDR 往返與 CBO 次數。比較整條鏈的 cycles、讀寫 bytes 及每個中間 tensor，避免只驗證最終 logits。
* **V transpose**：strided copy 已處理外部 TRANSPOSE / RESHAPE。PV 的 `adj_y = 0` 仍可能經過 [batch_matmul.cc](../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc) 的 `TransposeLast2Int8`。先量剩餘成本，再決定採用 4×4 byte transpose 或改變 V 的寫入 layout。

## 3. 用 FFN2 的 Activation Sparsity 減少實際發出的運算

在五筆公開測資擷取 FFN1 輸出，僅統計實際需要的列（末層只取 CLS）。FFN2 input 的 `zero_point = -128`。8,970,240 個元素中只有 768,863 個非零，**91.43% 為量化零**。同一模型 FC 權重的零值占比約 1.20%，優先研究 activation。

| Encoder | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 元素為零 | 76.4% | 87.7% | 94.6% | 95.1% | 96.8% | 95.9% | 93.5% | 94.7% |
| 4×4 全零 block | 21.1% | 44.7% | 67.5% | 70.9% | 80.2% | 72.6% | 64.6% | 80.4% |

對應 [GEMM scheduler](../Platform/hw/srcs/NPU.v) 的 `TM=4` 與每次讀取的 4 個 K lanes，576,000 個 block 中有 347,302 個全零（60.30%）。尾端只計有效列。若每個被跳過的 block 可省下 `512 / TN = 64` 次發射，理想可少約 **22.23 M issue cycles**。實際收益仍受 DMA、索引和 stall 限制。

1. 在載入 A 時比較 `q == zero_point`，每個 row tile 建立非零 K-word index。先用 Host 或 RTL counter 估計有效清單長度與 B tile 等待時間。
2. 讓 `cp_kw` 直接走訪有效 index，同步選取對應 B word。只關閉乘法器而照常遞增 counter 無法縮短執行時間。
3. 測試全零 tile 仍需輸出 bias、requant 與 clamp，另測首末 word、尾列、全非零、隨機 stall 和 ping-pong 切換。若 B DMA 已成為瓶頸，先改善權重傳輸與計算重疊。

## 4. 75 MHz 留作獨立實驗

70 MHz 已完成 local reset、`MEM.v` 的 `own_q`、RAS return 與 Softmax max pipeline 修正。依 [§3.5](design_status.md)，75 MHz 試作 WNS −0.887 ns，1,551 個 failing endpoints。再調頻時分別檢查 WB forwarding → branch → RAS flush，以及 D-cache tag → hit → `admit_stall` → inst queue CE。保留 CBO 結束後殘留 strobe 的位址保護。曾有版本 Golden 5/5 卻慢約 340 倍。

只從 [platform_config.h](../Platform/sw/app/platform_config.h) 的 `PLATFORM_CLOCK_HZ` 以 5 MHz 步進調整。檢查 post-route WNS、WHS、實際時脈與總秒數。不要改 AXI 介面、時序約束、`build_SoC.tcl` 或計數器。CPU 對照路徑為 `Platform/hw/srcs/sources_1/imports/{MEM,PipelineCtrl,Backend_top}.v`，在課程工作區的 `labs/TinyRISC-V-SoC-Platform/` 可查原始平台，在本 repo 查 Final Project 版本。

## 驗證與交接

從本 repo 根目錄執行。先保存對照版的 raw output bytes，再在候選版本重跑。現有 `--no-skip` 只關閉末層 CLS 最佳化，新的 Attention 路徑需另設開關。

```bash
make -C host_sim -j4
host_sim/build/bert_host --ops
host_sim/build/bert_host
host_sim/build/bert_host --no-skip
make -C host_sim/rtl_tb run
```

* 核對 `Total PASS: 5`、`Total FAIL: 0`、raw bytes、GEMM calls、MACs 和 fallback。Host 自測會額外執行部分 EW / Softmax，不能直接把這些次數當作板上呼叫數。
* 新增 TFLM 修改依 [官方 Files 規定](https://nycu-caslab.github.io/AAML2026/project/final_project.html#files) 放進 `Platform/sw/tflm_patches/` 並保留相對路徑。提交前核對現有直接修改的 TFLM 檔案是否也已納入。
* 確認沒有其他 Vivado 工作正在進行後，於 `Platform/` 執行 `make prog && make run`，選 `t`。兩個 make target 都會停止既有 Vivado / hw_server。分開記錄 default 與 `NPU_OP_PROFILE=1` 的結果。
* 每次在 `design_status.md` 補上 commit、單一變更、clock、五筆 cycles / 秒數、Golden、WNS / WHS、LUT / DSP / BRAM 及下一個瓶頸。

**課程對照**（AAML 工作區 `raw/lectures/`）：Lec 2 p.41–47 講 tiling 與 fusion，Lec 6 p.44–51、56–60 講資料重用與 OS / WS，Lec 7 p.32、43–52 講 Amdahl's Law 與 zero-point，Lec 10 p.26–27 的 Cnvlutin 示範用索引跳過零值。助教對等價跳過的補充見 `wiki/190_Final_Project_BERT_NPU.md` §2.3–2.4。
