# BERT-Medium NPU — 設計與進度（2026-12-21，Day 3：硬體 element-wise / softmax engine、GEMM 任意對齊、GEMM posted writes、strided copy engine）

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
| Day 3：NPU 加入 element-wise engine、softmax row engine，PE 乘法器改用 DSP | ✅ | board **5/5 PASS**；每筆 **約 0.151 B cycles**（0.487 B → 0.151 B，約 3.2 倍；5 筆 11.60 s）；Vivado timing **MET**（WNS +0.088 ns、WHS +0.014 ns），見 §3.1、§6.3 |
| Day 3（續）：GEMM 直接讀寫任意 byte 對齊的 A / B / C（不再複製） | ✅ | board **5/5 PASS**；每筆 **約 0.126 B cycles**（5 筆 628.4 M cycles、**9.67 s**）；Vivado **WNS +0.139 ns、WHS +0.008 ns**，見 §3.2、§6.3 |
| Day 4：GEMM writer 改成 posted writes（不等每段的 B response） | ✅ | board **5/5 PASS**；5 筆 **593.8 M cycles、9.13 s**（−5.5%）；BMM 每次 RUN 約 3 倍快；Vivado **WNS +0.255 ns、WHS +0.009 ns**，見 §3.3、§6.4 |
| Day 4（續）：NPU 加入 strided copy engine（TRANSPOSE、RESHAPE） | ✅ | board **5/5 PASS**；5 筆 **509.4 M cycles、7.84 s**（−14.2%）；TRANSPOSE 74.5 M → 10.5 M、RESHAPE 29.0 M → 10.0 M；Vivado **WNS +0.175 ns、WHS +0.014 ns**，見 §3.4、§6.5 |
| Day 5：時脈 65 → **70 MHz**（CPU / NPU timing 修正） | ✅ | board **5/5 PASS**；5 筆 **512.2 M cycles、7.316 s**（−6.7%；cycles +0.55%）；Vivado **WNS +0.019 ns、WHS +0.016 ns**，見 §3.5、§6.6 |
| Day 5：Attention 等價簡化（常數 scale 的層跳過 Q/K/QKᵀ，P、PV、FC_O 只算一列） | ✅ | board **5/5 PASS**；5 筆 **434.2 M cycles、6.202 s @70 MHz**（−15.2%）；只改軟體，見 §3.6、§6.7 |
| Day 5（續）：MEAN 的 row sum 上 NPU（copy engine 的 RUN_SUM 模式） | ✅ | board **5/5 PASS**；5 筆 **472.3 M cycles、6.746 s @70 MHz**（−7.8%）；Vivado **WNS +0.023 ns、WHS +0.006 ns**，見 §3.7、§6.8 |
| Day 5（合併）：Attention 等價簡化 + MEAN RUN_SUM | ✅ | board **5/5 PASS**；5 筆 **393.4 M cycles、5.621 s @70 MHz**（相對 70 MHz 基準 −23.2%，相對只有 attention 簡化 −9.4%），見 §6.9 |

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
  * 輸出每列 TN = 8 bytes 一段寫回（Day 3 起：任意 byte 位址，用 byte strobe，見 §3.2）。
* **AXI DMA**：burst ≤ 64 beats、不跨 4 KiB 邊界，沿用 Lab 5 的切段規則。
* **SW 介面**：CUSTOM-0，funct3 = 3，funct7 0–6 設定暫存器，7 = RUN。RUN 會阻塞，直到 C 寫進 DDR。
* **Cache coherence 用軟體處理**：A / B 做 `cbo.clean`，C 做 `cbo.flush`；FC 權重在 `.rodata`，永遠不會是 dirty，所以略過。另外加了 load-use barrier，確保 flush 完成後 RUN 才進 EX（template 沒有 Lab 5 的 NPU admission gate）。
* **對齊規則**：Day 2 時 K、lda、ldb 要是 4 的倍數，C / ldc / N 要是 8 的倍數，不符合就由 driver 複製到 scratch（attention 的 K = 125、N = 125 每次都要複製）。Day 3 改成硬體直接支援任意對齊，見 §3.2。

### 3.1 Day 3 新增的兩個 engine（同一個 `NPU.v`、同一個 AXI master，一次只跑一個）

* **Element-wise engine `NPU_EW`（funct3 = 4）**：int8 ADD / SUB / MUL / SQUARED_DIFFERENCE，運算元可為 FULL / COL / ROW / SCALAR broadcast。
  * CPU 只負責建兩張 256-entry int32 表（TFLM 每個 input 的 exact rescale；MUL 是 `offset + v`），engine 做查表 → 加/減/乘 → 與 GEMM 相同的 requant（SRDHM + RDBPOT）→ clamp，每 cycle 1 個元素。
  * 規則：N % 4 == 0、C 與 FULL 運算元 4-byte 對齊、COL/ROW buffer ≤ 2044 bytes；不符合時 driver 回傳 false，走原本的 CPU fast path。
  * 同一個 engine 也拿來當 DMA 複製（RESHAPE）：表 T1[v] = v、T2 = 0、requant ×1（`MultiplyByQuantizedMultiplier(v, 2^30, 1) = v`，256 個值逐一驗證過）。
  * Driver：`Platform/sw/project/npu_ew.{h,cc}`；呼叫點：`fast_ops.cc` 的 `AddLike` / `MulInt8Impl` / `CopyBytes`。
* **Softmax row engine `NPU_SM`（funct3 = 5）**：一次處理一個 row（D ≤ 1020，任意 byte 對齊）。
  * `STATS`：讀進 row，同時算 max；再算 `sum = Σ acc[max − x]`，經 `rd` 回傳給 CPU。
  * CPU 用 TFLM 的 `GetReciprocal(sum, 12)` 算出 `sc` 與 `shift = nbits + 23`（只有這一步留在 CPU）。
  * `OUT`：`y = clamp(RDBPOT(SRDHM(exp[max − x], sc), shift) − 128)`，用 `M_AXI_WSTRB` byte strobe 寫回（相鄰 row 共用的 word 不會被蓋掉）。
  * `acc[]` / `exp[]` 就是原本 CPU 版用 gemmlowp 建的表，所以每一步都是 TFLM 自己的整數運算；`sc ≥ 0` 且 `0 ≤ shift ≤ 31`（fast-path 條件）不成立的 row 會退回 CPU，實測 0 次。
  * Driver：`Platform/sw/project/npu_sm.{h,cc}`；呼叫點：`fast_ops.cc` 的 `SoftmaxInt8Impl`。
* **PE 乘法器改用 DSP48**：`psum` 加上 `(* use_dsp = "yes" *)`（RTL 行為不變）。128 個乘法器從約 12 K LUT 改成 DSP，NPU 由 22.3 K LUT 降到 7.3 K LUT，整顆 SoC LUT 80.4% → 56.7%。
  * 原因：加上 softmax engine 後第一次 build **WNS −0.055 ns**，violation 全在 template CPU（`EX/MEM forwarding → pc_reg CE`，19 級 logic、74% 是 routing），是擁塞造成的；改 DSP 後 WNS 回到 +0.088 ns。

### 3.2 Day 3（續）：GEMM 直接吃任意對齊的運算元

Day 3 前半段的 profile 裡，BMM 的 172 M cycles 中有 87 M 是 driver 的複製（copy_in 51 M + copy_out 36 M），因為 attention 的 K = 125、N = 125 不符合舊的對齊規則。改成硬體處理：

* **讀取端（A / B）**：每列從對齊的 word 開始讀，存進 buffer 時把相鄰兩個 beat 做 funnel shift（跟 driver 原本的 `copy_rows` 同一個做法）；K % 4 ≠ 0 時，最後一個 word 多出來的 byte 換成 `-a_off` / `-b_off`，乘積為 0。列的 byte 落在最後一個 beat 裡時，多一個 `RS_TAIL` 狀態把剩下的 word 寫進 buffer。
* **寫回端（C）**：requant pipeline 帶著每段的有效 byte 數（`cfg_nr` 是真正的 N，欄位 ≥ N 不寫），writer 把一段（≤ 8 bytes）移到對應的 byte lane，最多 3 個 beat，用 `M_AXI_WSTRB` 只寫有效 byte；跨 4 KiB 時拆成兩個 burst。
* **介面**：`DIM` 暫存器的 rs2 改成 `K | N << 16`（rs1 的 N 仍是 8 的倍數的 tile 數；rs2 高位為 0 時等於舊介面，所以舊 driver 在新 bitstream 上也能跑，實測 5/5、754.4 M）。
* **driver**：不再複製 A / C；只剩 N 不是 8 的倍數、而多讀的 TN−1 列超過 4 KiB 時才複製 B（BERT 不會發生）。`copy_rows_out` 與 `s_a` / `s_c` 兩個 64 KB scratch 都刪掉了。
* **成本**：NPU 7,293 → 7,713 LUT、DSP 146 → 147；WNS +0.139 ns。
* **驗證**：Verilator 隨機案例改成 2/3 是任意對齊（K 1–2048、A / B / C 的 byte offset 0–3、任意 stride、N_real = N − 0..7），另外加了 attention 原始 shape 與「每列 C 都跨 4 KiB」的 20 個案例，檢查整個 C 區域（含前後 guard 與列與列之間的空隙）；seeds 1 / 5 / 7 / 11 / 99 / 4242 / 12345 / 31337 全部 PASS，0 個協定錯誤。host 5/5，最終輸出 md5 與之前相同。

> ⚠️ **上板時找到的 bug（與新硬體無關，但之前是運氣好才沒發生）**：三個 driver 的 `s_sync_word`（`cache_sync_token()` 用來做 load-use barrier 的 4-byte global）被 GCC 放在 `.sbss.*`，template 的 `crt0` 不會清。softmax engine 的 `STATS` 用 `rs2 = D + token`，所以只要那個位址在 DDR 裡剛好不是 0，row 長度就錯了，engine 會寫超出 buffer（症狀：0/5 FAIL，而且之後的 `printf` 輸出亂掉）。換了 driver 之後 memory layout 改變才觸發。修法：token 在 load 之後用 `and rd, rd, zero` 強制為 0（仍保留 load-use 相依）。用二分法確認：舊 software + 新 bitstream 5/5、只讓 A/B 不複製 5/5、只讓 C 不複製 0/5；另外寫了板上 GEMM 自我測試（108 個任意對齊案例，含跨 4 KiB）在板子上全部 PASS，排除了硬體 writer；最後在逐次呼叫檢查的 build 裡發現計數器的初值不是 0，才找到 `.sbss`。

### 3.3 Day 4：GEMM writer 改成 posted writes

* **量測**（RTL sim perf 模式 + 板上 microbenchmark，見 §6.4）：BMM 在板上比 RTL sim 慢約 6 倍，FC 卻差不多。testbench 加上固定 DDR 延遲（`NPU_RLAT` / `NPU_BLAT`）後找到原因：writer 每寫一段（≤ 8 bytes）就停在 `WS_B` 等那段的 `BVALID`，所以 C 的每一段都付一次完整的寫入來回。QKᵀ（125×125×64）有約 2,000 段，K = 64 時運算時間蓋不住這個延遲；blat 每多 1 cycle，總時間約多 2,000 cycles。讀延遲的影響小很多。
* **改法**（`NPU.v` writer）：最後一個 W beat 送出後直接處理下一段，不等 B；`b_pend` 計算還沒收到 B 的寫入（最多 8 筆在途，同一個 AXI ID，interconnect 會照順序處理），`all_done` 多一個條件 `b_pend == 0`，所以 RUN 仍然要等全部寫入落地才結束，CPU 看到的行為不變。各段不會寫到同一個 byte；同一列相鄰兩段若共用一個 word，strobe 互不重疊，而且兩段在時間上隔了一整輪 m-tile。
* **板上寫回應延遲**：用改之前的 microbench（QKᵀ 85.2 K cycles）對照 sim 的延遲掃描，約 **34 cycles**。
* **驗證**：testbench 的 B response 改成可以多筆同時在途（原本是排隊依序倒數）；seeds 1 / 7 / 99 / 4242（隨機延遲）與 5 / 11（blat 40）、12345（rlat 25、blat 60）全部 813 PASS、0 個協定錯誤。
* **成本**：NPU 7,713 → 7,720 LUT；WNS +0.255 ns、WHS +0.009 ns。

### 3.4 Day 4（續）：strided copy engine `NPU_CP`（funct3 = 6）

* **用途**：attention 的 head split / merge（TRANSPOSE `[125,8,64] ⇄ [8,125,64]`，每筆 32 次）和 RESHAPE（64,000 bytes 的整塊複製，每筆 32 次）。之前 TRANSPOSE 在 CPU 上一次複製 64 bytes（約 7 cycles/byte），RESHAPE 借用 EW engine（約 2.8 cycles/byte）。
* **指令**：讀和寫各自描述成「rows 列、每列 len bytes、列距 pitch」：funct7 0 = src / dst、1 = len_r / rows_r、2 = len_w / rows_w、3 = pitch_r / pitch_w、7 = RUN；兩邊總長要相同。driver 會把列距等於列長的一邊合併成一列，所以 head split 是讀 125 列 × 64 bytes（列距 512）、寫 1 列 8,000 bytes，head merge 反過來。
* **硬體**（`NPU.v` 的 `NPU_CP` module）：讀、寫兩個位址產生器各自把列切成 ≤ 64 beats、不跨 4 KiB 的 INCR burst，中間是 256 words 的 FIFO（distributed RAM）。讀 burst 只有在 FIFO 有空間放下整段時才送 AR（所以 RREADY 一直是 1）；寫 burst 只有在整段資料都進了 FIFO 才送 AW（W 中間不會斷）；寫入和 GEMM 一樣是 posted writes，RUN 要等所有 B 回來才結束。只支援 4-byte 對齊（BERT 的 tensor 都是），不符合規則時 driver 回傳 false，由 CPU 接手。
* **軟體**：`Platform/sw/project/npu_cp.{h,cc}`。`fast_ops::TransposeInt8Impl` 挑最外面幾維中最大的一維當 engine 的列（BERT 是 125），其餘維度在 CPU 上迴圈（每次 TRANSPOSE 8 個 RUN）；cache 維護每個 op 只做一次（clean 整個輸入、flush 整個輸出）。`fast_ops::CopyBytes`（RESHAPE）≥ 4 KiB 時改走這個 engine。
* **SoC 限制**：block design 裡 SmartConnect 的 `NUM_READ_OUTSTANDING` / `NUM_WRITE_OUTSTANDING` 都是 2（不能改）。testbench 加了 `NPU_MAXR` / `NPU_MAXW` 模擬這個限制；但 posted-write 版本在板上的 QKᵀ（27.1 K cycles）比 `NPU_MAXW=2` 的模擬（45 K）快很多，所以板上實際接受的寫入數應該不只 2。讀取最差情況（rlat 45、只能 2 筆）下 head split 一個 tensor 約 46 K cycles。
* **RTL sim**（0% stall，rlat 15、blat 34）：RESHAPE 64,000 bytes 16.9 K cycles（3.79 B/cycle）；head split 8 個 head 17.8 K、merge 19.6 K（含 config 指令）。
* **成本**：SoC LUT 36,427 → 37,197（+770）；WNS +0.175 ns、WHS +0.014 ns。

### 3.5 Day 5：時脈 65 → 70 MHz（timing 修正）

時脈只由 `Platform/sw/app/platform_config.h` 的 `PLATFORM_CLOCK_HZ` 決定（`build_SoC.tcl` 讀它設定 clk_wiz 的 CLKOUT2），現在是 `70000000u`。65 MHz 的 routed checkpoint 中，最差的幾類路徑與對應修改：

| 路徑（65 MHz slack） | 修改 | 檔案 |
|---|---|---|
| reset recovery：`proc_sys_reset` → CPU / NPU 數千個 async-reset flop（+0.175） | 在 CPU 與 NPU 內各加一組本地 reset（async assert、兩級 sync release，`max_fanout`）；`tb_npu.cpp` reset 後多等 4 cycles | `CPU.v`、`NPU.v` |
| CPU：`EX_MEM` → `dispatch_is_fast` → dcache 位址 mux → tag LUTRAM → hit → `mem_confirmed_hit` → `admit_stall` → inst / pc queue CE（+0.249） | dcache 位址 mux 的選擇改成一個 register `own_q`：預設是 EX/MEM 的位址，只有 slow path（LSU / MMU）在途中時才換成 MMU 的位址 | `MEM.v` |
| CPU：register file（negedge 寫入，半個 cycle）→ 32-bit adder → `jalr_target` | RAS 預測的 return（`jalr x0, 0(ra)`）imm = 0，直接用 register 值；imm ≠ 0 的 `jalr` 標成 invalid，走原本「不確定就 flush」的路徑（不會算錯，cycles +0.55%） | `Backend_top.v` |
| NPU：softmax engine 的 row max（`c_off` → `rmax`，19 級，+0.602） | max 拆成兩級 pipeline（先暫存一個 word，再做 4 → 1 比較） | `NPU.v`（`NPU_SM`） |

* ⚠️ **`MEM.v` 第一版的錯誤（已修正）**：第一版用 `slow_own`（slow path 的 dispatch 到 writeback）決定位址。LSU 的 `cbo.flush / clean / inval` 是**一直保持到 MMU 回應的 level**，MMU 又再 register 一次，所以 access 結束後的那一個 cycle，dcache 仍看得到 strobe；那時 `slow_own` 已經放掉，位址換成 EX/MEM 裡下一條指令的值，殘留的 strobe 就作用在不相干的 cache line 上。結果仍然正確（5/5 PASS），但幾乎每次 access 都 miss：**每筆 34.7 G cycles（約 340 倍）**。修正：`own_q` 的 D = `slow_own` 的下一個值 OR LSU 的 flush / inval / writeback level，正好涵蓋那一個 cycle，且位址 mux 前仍只有一個 register。那一個 cycle 不可能有 fast path 的 dispatch：下一個 mem op 會在 ID 等到 `mem_busy` 放掉，最快兩個 cycle 後才 dispatch。
* 用 bisect 確認：只把 `MEM.v` 換回舊版（其餘修改都保留）時，板上 512.15 M cycles、5/5 PASS（該版 WNS −0.058 ns，只用來 bisect）。
* **75 MHz 尚未達成**（WNS −0.887 ns，1,551 個 endpoint）：剩下 (1) WB forwarding → branch compare → RAS flush → inst buffer，(2) dcache tag compare → hit → `admit_stall` → inst queue CE。兩者都需要再加 CPU pipeline 級數。

### 3.6 Day 5：Attention 等價簡化（助教核准 #1、#2）

* **條件**（`cls_skip::Plan()`，不計時；不寫死層號、op index、測資或常數值）：找 `BMM(Q,Kᵀ) → MUL(scale) → ADD… → SOFTMAX → BMM(P,V) → TRANSPOSE/RESHAPE → FC_O`。用該 MUL 自己的量化參數與 TFLM int8 MUL 運算（`reference_integer_ops::MulElementwise`）把 256 種輸入全部算過，輸出全相同才啟用；其餘 ADD 輸入必須沿 query 軸 broadcast（mask 是 `[1,1,1,125]`）。成立時 SOFTMAX 的輸入每一列（每個 head）都相同。BERT-Medium 有 6 層成立（第 1、3、4、6、7、8 層）。
* **執行期**：QKᵀ 和只供給它的 Q / K FC、RESHAPE、TRANSPOSE 跳過（每筆 42 個 op）；scale MUL、mask ADD、SOFTMAX、PV 每個 head 只算 row 0（沿用 [CLS] skip 的 row-0 路徑；MUL 讀到的 QKᵀ 是舊資料也沒關係，輸出與輸入無關）；FC_O 算 row 0 後複製到 125 列（第 8 層已被 [CLS] skip 限制，不複製），residual ADD 照常全算。
* **檔案**：`Platform/sw/project/cls_skip.{h,cc}`；`fully_connected.cc`、`reshape.cc`、`tflm_patches/.../{batch_matmul,transpose}.cc` 各加 skip 判斷；FC 加 row 0 broadcast。
* **驗證**（host）：公開 5 筆 logits 與每筆 30 個完整 hidden state（residual / LayerNorm 的 ADD 輸出，125×512）在 `--no-attn` 與預設之間逐 byte 相同；隨機 token、mask 長度 1、2、7、63、124、125 共 8 組也全部相同（`AAML_RAND=L:seed bert_host --dump 0`）。GEMM 885 → 585 次、14,665 M → 12,463 M MAC（M = 1 仍佔滿 4 列的 PE tile）。
* ⚠️ **順帶修正的平台 bug**：`runtime/crt0.s` 只清 `[__bss_start, __bss_end)`，之後的 `.sbss`（我們的 4-byte 全域變數，以及 newlib 的 `__malloc_top_pad`、`__malloc_max_*`、`errno`）保留 DDR 殘值。`__malloc_top_pad` 是垃圾時 malloc 失敗，`printf("%f")` 印出亂碼（PASS 判斷不受影響）。是否發生取決於連結版面與 DDR 內容；這次 .bss 變大後在板上出現。修正：`Platform/sw/main.cc` 的 `main()` 一開始把 `[__bss_end, _end)` 清零。

### 3.7 Day 5（續）：MEAN 的 row sum（`NPU_CP` 的 RUN_SUM，funct7 = 6）

* **用途**：LayerNorm 的兩個 MEAN（每筆 34 次，每次 125 rows × 512 bytes；最後一層 [CLS] 只算 row 0）。之前 CPU 每次約 500 K cycles，大部分是從 DDR 讀 64 KB 的 cache miss（輸入是 NPU 剛寫回 DDR 的）。
* **硬體**：RUN_SUM 和 RUN 用同一組設定（funct7 0–3）與同一個 reader，差別只在 R 資料：每個 beat 的 4 個 signed byte 先 register，再加總累加；一個 row 的最後一個 word 進來時，把 int32 sum 推進 FIFO，writer 用原本的 posted write 寫回。FIFO 空間的保留改成「每個 row 的最後一個 burst 保留 1 word」，所以 row 數不受 FIFO 深度限制。funct7 = 7 仍是一般 copy，start 時依 funct7 決定模式。
* **軟體**：`npu_cp_rowsum()`（`npu_cp.{h,cc}`）；`fast_ops::MeanInt8Impl` 先用它算所有需要的 row（[CLS] 時用 pitch = depth × row_period 只讀 row 0），sums 寫在 `.bss` 的 `s_mean_sums[1024]`，CPU 再做和 TFLM 相同的 float finalize。不符合規則（未 4-byte 對齊）時整個 op 回到 CPU 版本。
* **先試過、但被捨棄的純軟體做法**：用 softmax engine 算 `Σ acc[max − x]`（`acc[d] = d`），每個 row 跑兩次 stats 來解出 max。結果正確，但每次 stats 每元素要 2 cycles 以上，板上反而變慢（512.2 M → 526.4 M）。
* **RTL sim**：125×512 的 RUN_SUM 16.1 K cycles（3.98 B/cycle，0% stall）；200 個隨機 RUN_SUM（最多 1,200 rows，每次之後接一個一般 copy 確認模式有切回）× 5 組 seed / latency（含 `NPU_MAXR/MAXW = 2`），全部 PASS、0 protocol error。
* **成本**：SoC LUT 37,317（58.9%）；WNS +0.023 ns、WHS +0.006 ns @70 MHz。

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
* **Vivado post-route（65 MHz，`Platform/build/reports/`）**：timing **MET**，WNS = +0.360 ns、WHS = +0.012 ns。（Day 1 的數字；Day 3 見 §6.3。）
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

### 6.3 Day 3：硬體 element-wise / softmax engine（board，65 MHz）

每一步都依序過四關：Verilator（`host_sim/rtl_tb`，30% 隨機 stall，檢查 AXI 協定、4 KiB 邊界、輸出範圍外的 guard bytes）→ host 5/5 且最終輸出 bytes 與前一版相同（md5 `068b9542…`）、self-test 2240 次 bit-exact → Vivado timing → 板上 5/5。

| 版本（正式 build，5 筆合計） | cycles | 時間 @65 MHz | 主要變化 |
|---|---:|---:|---|
| Day 2 結束 | 2,430 M | 37.4 s | — |
| + EW engine（ADD / SUB / MUL / SQDIFF 上硬體） | 1,065 M | 16.4 s | 5 筆共 700 次 EW 呼叫、0 reject |
| + Softmax row engine | 877 M | 13.5 s | SOFTMAX 251 M → 33 M（35,040 rows，0 個 CPU fallback row） |
| + PE 乘法器改 DSP（timing 修正，cycles 不變）+ BMM 複製改 word / 不再複製 B | 765 M | 11.8 s | BMM 272 M → 172 M |
| + RESHAPE 走 EW engine 複製 | 754 M | 11.60 s | RESHAPE 58 M → 29 M（profile build） |
| + GEMM 直接讀寫任意對齊的 A / B / C（§3.2）、`.sbss` token 修正 | **628 M** | **9.67 s** | BMM 172 M → 82 M（copy_in / copy_out 87 M → 0） |
| + GEMM posted writes（§3.3，Day 4） | **594 M** | **9.13 s** | BMM 82.5 M → 58.3 M、FC 156.9 M → 146.6 M（profile build） |
| + strided copy engine：TRANSPOSE、RESHAPE（§3.4，Day 4） | **509 M** | **7.84 s** | TRANSPOSE 74.5 M → 10.5 M、RESHAPE 29.0 M → 10.0 M（profile build） |
| + 時脈 70 MHz（§3.5，Day 5；本列時間 @70 MHz） | **512 M** | **7.316 s** | cycles +0.55%（`jalr` imm ≠ 0 改 flush） |

* **正確性**：最後一版 5/5 PASS（628,295,869 cycles，每筆約 125.7 M；兩次 build 結果 628.39 M / 628.30 M）。Vivado：**WNS +0.139 ns、WHS +0.008 ns**；LUT 36,388（57.4%）、DSP 151 / 240、BRAM tile 94。NPU 本身 7.7 K LUT、147 DSP。
  * 754 M 那一版（GEMM 還要求對齊）：WNS +0.088 ns、WHS +0.014 ns，LUT 35,948（56.7%）、DSP 150；**從乾淨 clone + patch 重新合成並上板也是 5/5、754.05 M**。
* **RTL 測試**：GEMM 隨機案例 + EW 隨機案例 + SM 隨機案例（D 1–1020、輸入 / 輸出任意 byte 對齊、ties 與 −128）+ SM 邊界案例（D ∈ {1–5, 124, 125, 1017–1020} × 16 種對齊，176 個）；seeds 1/3/5/7/99/777/4242/12345 全部 PASS、0 個協定錯誤。
  * 抓到一個 bug：`nwords()` 原本用 10-bit 算 `off + D + 3`，D ≥ 1018 時溢位成 0 → 整個 row 沒讀。BERT 的 D = 125 不會觸發，但已修並加了邊界測試。
* **op 分布（GEMM 對齊前，754 M 那一版）**（profile build，5 筆合計 721.7 M cycles）：

| Op | calls | cycles | 占比 | 在哪裡算 |
|---|---:|---:|---:|---|
| BATCH_MATMUL | 80 | 171.9 M | 23.9% | NPU GEMM；其中 copy_in 51 M、copy_out 36 M（driver 補齊複製） |
| FULLY_CONNECTED | 250 | 156.8 M | 21.8% | NPU GEMM（接近 128 MAC/cycle 上限） |
| MEAN | 170 | 83.5 M | 11.6% | CPU |
| TRANSPOSE | 160 | 74.2 M | 10.3% | CPU（64-byte 段複製） |
| ADD | 335 | 70.9 M | 9.8% | NPU EW |
| MUL | 300 | 54.6 M | 7.5% | NPU EW |
| SOFTMAX | 40 | 33.3 M | 4.6% | NPU SM + CPU reciprocal |
| RESHAPE | 165 | 29.0 M | 4.0% | NPU EW（複製） |
| SUB / SQUARED_DIFFERENCE / RSQRT | 90 / 85 / 85 | 16.4 / 16.2 / 8.2 M | 5.5% | NPU EW / NPU EW / CPU |

* GEMM 各階段（885 次呼叫合計）：copy_in 51.5 M、cache walk 26.3 M、NPU run 177.4 M、copy_out 35.9 M。
* **最終 op 分布（628 M 版本）**（profile build，5 筆合計 631.9 M cycles）：

| Op | cycles | 占比 | 在哪裡算 |
|---|---:|---:|---|
| FULLY_CONNECTED | 156.8 M | 24.9% | NPU GEMM |
| MEAN | 84.6 M | 13.4% | CPU |
| BATCH_MATMUL | 82.3 M | 13.0% | NPU GEMM（不再複製；copy_in 13 K、copy_out 3.5 K 只剩計時誤差） |
| TRANSPOSE | 74.5 M | 11.8% | CPU |
| ADD | 70.8 M | 11.2% | NPU EW |
| MUL | 53.7 M | 8.5% | NPU EW |
| SOFTMAX | 33.1 M | 5.2% | NPU SM |
| RESHAPE | 28.9 M | 4.5% | NPU EW |
| SUB / SQUARED_DIFFERENCE / RSQRT | 16.3 / 16.2 / 8.2 M | 6.4% | NPU EW / NPU EW / CPU |

  GEMM 各階段：cache walk 23.7 M、NPU run 178.1 M；SM 35,040 rows、0 個 CPU fallback；EW 860 次、0 reject。
* ⚠️ **板子要每次 run 前重新 `make prog`**：今晚 4 次卡住（`!@#` 之後沒輸出，或 `Samples: 5` 之後沒輸出）都發生在「同一次 program 之後的第二次 run」；重新 `make prog`（不會重新合成）之後同一個 binary 就 5/5 PASS。Day 2 的 clean-clone binary（`eeba8b6`，還沒有新 engine）也遇過，所以不是新 engine 造成的；修掉 `.sbss` token 之後（§3.2）同一個 628 M binary 不重新 program 連跑第二次仍然卡在上傳後，所以原因也不是 token。助教的流程是 `make prog` → `make run`，每次都是剛 program 完。

### 6.4 Day 4：GEMM posted writes（board，65 MHz）

兩個 bitstream 都用同一個 profile binary（`-DNPU_OP_PROFILE=1`，會印每種 GEMM shape 的 cache / RUN cycles，並跑一組 microbenchmark），每次都是剛 program 完就跑。

* 正式 build：**5/5 PASS，593,759,340 cycles**（628 M 版本的正式 binary 原封不動，只換 bitstream）。正式 binary 重新編譯後與 628 M 版本逐 byte 相同（profile 相關程式碼都在 `#if NPU_OP_PROFILE` 裡）。

| GEMM shape（M×N×K） | 每次 RUN：628 M 版本 | posted writes |
|---|---:|---:|
| QKᵀ 125×125×64 | 85.2 K | **27.1 K** |
| PV 125×64×125 | 48.6 K | **20.5 K** |
| FC 125×512×512 | 329.5 K | 293.8 K |
| FFN1 125×2048×512 | 1,223 K | 1,081 K |
| FFN2 125×512×2048 | 1,173 K | 1,173 K |

* profile build 總計 635.6 M → 601.2 M；BATCH_MATMUL 82.5 M → 58.3 M，FULLY_CONNECTED 156.9 M → 146.6 M。
* **BMM 剩下的時間大多不在 NPU**：BMM 的 GEMM RUN 合計 13.3 M、cache walk 7.7 M，其餘約 36 M 是 `batch_matmul.cc` 在 CPU 上把 PV 的 V 轉置（`adj_y = 0`；op 23 QKᵀ 1.72 M vs op 31 PV 5.83 M，5 筆合計）。`fast_ops::TransposeLast2Int8` 目前一次寫一個 byte、每次跳 125 bytes，約 14 cycles/byte。
* ⚠️ profile 用的計數器也踩到 `.sbss`：第一版的 `static int s_nshapes = 0` 被放進 `.sbss`，初值不是 0，板子在第一次推論就卡住。改成把計數與表格放進同一個 struct（> 8 bytes，進 `.bss`）。

### 6.5 Day 4（續）：strided copy engine（board，65 MHz）

* 正式 build：**5/5 PASS，509,354,467 cycles（7.84 s）**，每筆約 101.9 M。
* profile build：5/5 PASS，512.0 M（之前 601.2 M）。5 筆共 320 個 op、1,440 個 RUN（160 個 TRANSPOSE × 8 + 160 個 RESHAPE）、19.4 MiB，0 reject。

| Op（5 筆合計） | posted writes 版本 | + copy engine | 每次 |
|---|---:|---:|---:|
| TRANSPOSE（160 次） | 74.5 M | **10.5 M** | 466 K → 65 K |
| RESHAPE（165 次） | 29.0 M | **10.0 M** | 176 K → 61 K |

* 每次約 60 K cycles 裡，engine 本身約 17–30 K（RTL sim），其餘主要是兩段 64 KB 的 cache walk（約 4,000 條 `cbo` 指令）。
* profile 排序變成：FC 28.7%、**MEAN 16.4%（83.8 M，沒變過）**、ADD 13.8%、BMM 11.2%、MUL 10.4%、SOFTMAX 6.5%。

### 6.6 Day 5：70 MHz（board）

* 正式 build：**5/5 PASS，512,170,529 cycles，7.316 s @70 MHz**；每筆 102.4–102.5 M（65 MHz 版本每筆 101.8–102.0 M）。
* Vivado：**WNS +0.019 ns、WHS +0.016 ns**，0 failing endpoints。
* 第一版 `MEM.v`（§3.5 ⚠️）：WNS +0.153 ns，板上 5/5 PASS 但每筆 34.7 G / 52.1 G cycles，已捨棄。

### 6.7 Day 5：Attention 等價簡化（board，70 MHz）

* 正式 build：**5/5 PASS，434,181,753 cycles，6.202 s**；每筆 86.8–87.0 M（之前 102.4 M）。輸出值與 golden 一致。

### 6.8 Day 5（續）：MEAN 上 NPU（board，70 MHz）

* 正式 build：**5/5 PASS，472,262,065 cycles，6.746 s @70 MHz**；每筆 94.42–94.55 M（之前 102.4–102.5 M）。
* 每筆少約 8 M cycles，也就是每次 MEAN 少約 235 K（原本約 500 K）。剩下的主要是 CPU 的 float finalize（125 rows）與 64 KB 的 cache clean。

### 6.9 Day 5（合併）：Attention 等價簡化 + MEAN（board，70 MHz）

* 正式 build（`79cbd52`，RUN_SUM bitstream）：**5/5 PASS，393,441,466 cycles，5.621 s @70 MHz**；每筆 78.64–78.80 M。兩項優化的節省大致相加：attention 簡化約 −78 M，MEAN 約 −40 M。
* 對照：只有 attention 簡化的軟體在同一個 bitstream 上 5/5 PASS、434,203,663 cycles，與舊 bitstream 的 434,181,753 幾乎相同，表示 RUN_SUM 的硬體改動不影響其他路徑。
* ⚠️ **Build 陷阱**：`Platform/sw/Makefile` 只在 build 目錄第一次建立時把 `tflite-micro/` 複製到 `Platform/build/sw/src`（`$(TFLM_SRC_STAMP)` 規則的 `if [ ! -d ... ]`），之後改 `tflite-micro/` 底下的 kernel 不會同步。第一次合併時在舊的 build 目錄增量編譯，`fully_connected.cc` / `add.cc` / `reshape.cc` 仍是 attention 簡化之前的版本：Q/K FC 沒跳過（+20 M cycles），FC_O 只算 row 0 卻沒有複製到其他 row，結果 **0/5 FAIL**。**改過 `tflite-micro/` 之後先 `rm -rf Platform/build/sw` 再 build。** 助教 clone 後是全新 build，不受影響。

## 7. 下一步優化（供分工討論）

**2026/12/21 接手建議**：先看 [70 MHz 後的最佳化方向與驗證方法](optimization_roadmap.md)。以 §6.6 為比較基準，優先驗證 Attention 等價簡化，再依新版 profile 決定 LayerNorm 與 FFN2 的投入順序。

Day 1 列的大項（Softmax、LN 鏈、[CLS] 跳過）在 Day 2 用 CPU 做完；Day 3 把 element-wise 與 softmax 移到硬體（§3.1、§6.3），GEMM 改成直接吃任意對齊的運算元（§3.2）。剩下的方向（依 §6.3 的 profile 排序）：

| 方向 | 預期效益 | 難度 | 依據 |
|---|---|---|---|
| ~~**MEAN**（LayerNorm 的 row 平均）~~ | Day 5 完成：每筆約 −8 M（512.2 M → 472.3 M） | — | §3.7、§6.8 |
| **BMM 內的 V 轉置**（PV 的 `adj_y = 0`，CPU 上約 36 M）：`TransposeLast2Int8` 改成 4×4 word 區塊轉置 | 約 20–25 M | 低 | §6.4 |
| ~~attention 的 TRANSPOSE / RESHAPE 改 NPU strided copy~~ | Day 4 完成：103.5 M → 20.5 M | — | §3.4、§6.5 |
| EW engine 把讀 / 算 / 寫重疊（chunk 雙緩衝）、一次處理一個 word | ADD/MUL/SUB/SQDIFF 合計約 25%（628 M 版本）；EW 相關 op（含 RESHAPE）板上 185.9 M cycles / 57.0 M 元素 ≈ 3.3 cycles/元素（含 driver 與建表），RTL sim 約 1.7 | 中 | §6.3 |
| FC：PE 陣列加大（例如 TN 8 → 16） | FC 約 25%，已接近 128 MAC/cycle 上限 | 高：DSP 已用 151 / 240，加倍要 +128 DSP，放不下；要部分乘法器改回 LUT（LUT 57%，之前 LUT 多時 timing 就失敗過） | §3.1 |
| ~~時脈往上（70 MHz）~~ | Day 5 完成：7.84 s → 7.316 s | — | §3.5、§6.6 |
| 時脈 75 MHz | 約 −0.5 s | **高**：WNS −0.887 ns；剩 WB forwarding → branch → RAS flush，以及 dcache hit → `admit_stall`，要再加 CPU pipeline 級數 | §3.5 |
| LN 鏈融合，逐 row 執行 | 只省記憶體流量 | 中高 | 助教允許 kernel fusion |

## 8. 修改的檔案（README 要給助教看）

* `Platform/hw/srcs/NPU.v`：GEMM engine，**必改**。Day 3 加上 `NPU_EW`、`NPU_SM` 兩個 module、AXI mux 與 `M_AXI_WSTRB`（port 本來就在，原本固定 `4'b1111`），PE 乘法器改 DSP，GEMM 的 reader / writer 改成任意對齊；Day 4 writer 改成 posted writes（`b_pend`），並加上 strided copy engine `NPU_CP`（funct3 = 6）；Day 5 `NPU_CP` 加 RUN_SUM（funct7 = 6，MEAN 的 row sum）。
* CPU（Day 5，timing）：`Platform/hw/srcs/sources_1/imports/CPU.v`（本地 reset）、`MEM.v`（dcache 位址選擇改由 register `own_q` 決定）、`Backend_top.v`（`jalr` 預測目標不經 adder）；`Platform/sw/app/platform_config.h`：`PLATFORM_CLOCK_HZ` = 70 MHz。
* `tflite-micro/.../reference/fully_connected.h`：新增 `FullyConnectedInt8Npu`，**必改**。
* `tflite-micro/.../reference/batch_matmul.h`：int8 走 NPU，**必改**。
* `tflite-micro/.../micro/kernels/fully_connected.cc`：int8 路由到 NPU 版本。屬於「與模型相關的 TFLM op 檔」；原 reference 版本在 `integer_ops/` 下，不在必改清單內，所以需要這行路由。
* `Platform/sw/project/npu_gemm.{h,cc}`、`npu_ew.{h,cc}`、`npu_sm.{h,cc}`、`npu_cp.{h,cc}`：四個 engine 的 driver。
* `Platform/sw/project/fast_ops.{h,cc}`、`cls_skip.{h,cc}`：CPU 快速路徑（會優先呼叫 EW / SM engine）和 [CLS] 跳過。
* `tflite-micro/.../micro/kernels/{add,sub,mul_common,squared_difference,reduce_common,softmax,elementwise,reshape}.cc`、`Platform/sw/tflm_patches/.../{transpose,batch_matmul}.cc`：hook 進 `fast_ops` / `cls_skip`（每個 kernel 開一個 `cls_skip::NodeScope`，完整清單見 README）。
* `Platform/sw/app/tflm_runner.cc`：`AllocateTensors()` 之後呼叫一次 `cls_skip::Plan(model)`（不計時）。`tflite-micro/.../micro/micro_graph.cc` 已還原成 upstream（0 diff）。
* `host_sim/`：開發用模擬器，不影響 `make prog` / `make run`。
