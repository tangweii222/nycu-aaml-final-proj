`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////
// NPU: int8 GEMM engine for the BERT-Medium Final Project
//
// Computes, for 0 <= m < M, 0 <= n < N:
//   acc        = sum_k (A[m][k] + a_off) * (B[n][k] + b_off) + bias[n]
//   C[m][n]    = clamp(MultiplyByQuantizedMultiplier(acc, mult, shift)
//                      + out_off, act_min, act_max)
// i.e. TFLM per-tensor int8 FullyConnected (A = input, B = filter) and int8
// BatchMatMul. Requantization is the gemmlowp double-rounding
// MultiplyByQuantizedMultiplier, bit-exact (see host_sim/npu_ref.h).
//
// Dataflow (Lec 6 output-stationary tiling, Lab 3/5 systolic heritage):
//   * All of A (M <= 128 rows, K <= 2048 bytes) is loaded once into TM banks
//     (row m -> bank m % TM).
//   * B is streamed in tiles of TN rows into a ping-pong buffer; the next
//     tile (and its bias) is fetched while the current one is computed.
//   * A TM x TN PE array; every PE does a 4-lane int8 dot product per cycle
//     (one 32-bit word of A and B) => TM*TN*4 MAC/cycle.
//   * Finished TM x TN tiles go through a shared requant pipeline and are
//     written back per output row segment (<= TN bytes, any byte address,
//     byte strobes; columns >= N are not written).
//
// Software contract (Platform/sw/project/npu_gemm.h), CUSTOM-0 funct3 = 3:
//   funct7 0: A base, lda      1: B base, ldb      2: C base, ldc
//          3: M | N_tiles<<16, K | N<<16 (N = 0: N_tiles)
//          4: a_off|b_off<<16, out_off|min<<16|max<<24
//          5: mult, shift      6: bias base (0 = none)
//          7: RUN (instruction completes when C is in DDR)
// Rules: N_tiles multiple of TN, N_tiles - TN < N <= N_tiles (rows N..N_tiles-1
// of B are read, their outputs dropped); bias base 4-byte aligned; A/B/C bases
// and strides any byte; 1 <= M <= 128; 1 <= K <= 2048; if K % 4 != 0 the last
// word of each A / B row is padded with -a_off / -b_off, so one of them must
// fit in int8. Cache coherence is handled in software (cbo.clean on A/B,
// cbo.flush on C before RUN).
//////////////////////////////////////////////////////////////////////////////

module NPU #(
    parameter TM    = 4,      // A rows in parallel
    parameter TN    = 13,     // B rows (output columns) in parallel
    parameter MAXM  = 128,
    parameter MAXKW = 512     // max K / 4
) (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    output [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    // ------------------------------------------------------------------
    // Derived sizes
    // ------------------------------------------------------------------
    localparam SLOTS   = MAXM / TM;           // A rows per bank (32)
    localparam SLOT_W  = $clog2(SLOTS);       // 5
    localparam KW_W    = $clog2(MAXKW);       // 9
    localparam ADEPTH  = SLOTS * MAXKW;       // words per A bank
    localparam AADDR_W = SLOT_W + KW_W;       // 14
    localparam TMI_W   = (TM > 1) ? $clog2(TM) : 1;
    localparam TNI_W   = (TN > 1) ? $clog2(TN) : 1;
    localparam TNW     = TN / 4;              // output words per row
    // The software driver is built for TN = 13 (npu_gemm.h NPU_TN): a block
    // design that passes another TN must fail elaboration, not build a
    // bitstream the driver silently mis-drives.
    generate if (TN != 13) begin : g_tn_must_match_npu_gemm_h
        NPU_TN_does_not_match_software_NPU_TN u_tn_check ();
    end endgenerate
    // N/TN for N a multiple of TN (< 8192 tiles): (N * ceil(2^16/TN)) >> 16
    localparam [16:0] NT_RECIP = (65536 + TN - 1) / TN;

    localparam [2:0] FUNCT3_GEMM = 3'd3;
    localparam [2:0] FUNCT3_EW   = 3'd4;
    localparam [2:0] FUNCT3_SM   = 3'd5;
    localparam [2:0] FUNCT3_CP   = 3'd6;
    // GEMM-engine AXI drive (muxed with the element-wise engine below)
    reg [31:0] g_awaddr, g_wdata, g_araddr;
    reg        g_awvalid, g_wlast, g_wvalid, g_arvalid;


    // ------------------------------------------------------------------
    // Fixed AXI attributes
    // ------------------------------------------------------------------
    reg  [7:0] g_awlen;
    reg  [3:0] g_wstrb;
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_BREADY  = 1'b1;

    reg  [7:0] ar_len_r;

    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // ------------------------------------------------------------------
    // Configuration registers
    // ------------------------------------------------------------------
    reg [31:0] cfg_a, cfg_lda, cfg_b, cfg_ldb, cfg_c, cfg_ldc, cfg_bias;
    reg [ 7:0] cfg_m;
    reg [15:0] cfg_n;              // N rounded up to TN (tiles)
    reg [15:0] cfg_nr;             // real N (columns written)
    reg [11:0] cfg_k;              // real K (bytes per row, 1..MAXKW*4)
    reg signed [15:0] cfg_aoff, cfg_boff, cfg_ooff;
    reg signed [ 7:0] cfg_amin, cfg_amax;
    reg signed [31:0] cfg_mult;
    reg [ 4:0] cfg_ls, cfg_rs;      // left / right shift derived from shift

    wire [KW_W:0]  kw_total = ({1'b0, cfg_k} + 13'd3) >> 2; // ceil(K/4) (1..512)
    wire [1:0]     k_tail   = cfg_k[1:0];                   // bytes in the last word (0 = 4)
    wire [7:0]     pad_a    = 8'd0 - cfg_aoff[7:0];          // a + a_off == 0
    wire [7:0]     pad_b    = 8'd0 - cfg_boff[7:0];
    reg  [12:0]    nt_total;                               // N/TN (registered)
    always @(posedge clk) nt_total <= ({16'd0, cfg_n} * {15'd0, NT_RECIP}) >> 16;
    wire [7:0]     mt_total = (cfg_m + TM - 1) / TM;       // ceil(M/TM)

    // ------------------------------------------------------------------
    // Local reset: asynchronous assert, synchronous release, driver replicated
    // by Vivado (max_fanout) so the recovery paths to the NPU's registers do
    // not have to cross the die from the SoC reset block.
    // ------------------------------------------------------------------
    reg rst_n_m;
    (* max_fanout = 128 *) reg rst_n_l;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin rst_n_m <= 1'b0; rst_n_l <= 1'b0; end
        else        begin rst_n_m <= 1'b1; rst_n_l <= rst_n_m; end
    end

    // ------------------------------------------------------------------
    // CPU command handling / top-level run control
    // ------------------------------------------------------------------
    reg running;       // RUN in progress
    reg ew_running;    // element-wise RUN in progress
    wire ew_done;
    reg sm_running;    // softmax command in progress
    wire sm_done;
    wire [31:0] sm_result;
    reg cp_running;    // strided copy RUN in progress
    wire cp_done;
    reg run_pulse;     // 1-cycle kick to the engines

    wire all_done;

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            NPU_out   <= 32'd0;
            NPU_done  <= 1'b0;
            running   <= 1'b0;
            ew_running <= 1'b0;
            sm_running <= 1'b0;
            cp_running <= 1'b0;
            run_pulse <= 1'b0;
            cfg_a <= 0; cfg_lda <= 0; cfg_b <= 0; cfg_ldb <= 0;
            cfg_c <= 0; cfg_ldc <= 0; cfg_bias <= 0;
            cfg_m <= 0; cfg_n <= 0; cfg_nr <= 0; cfg_k <= 0;
            cfg_aoff <= 0; cfg_boff <= 0; cfg_ooff <= 0;
            cfg_amin <= -8'sd128; cfg_amax <= 8'sd127;
            cfg_mult <= 0; cfg_ls <= 0; cfg_rs <= 0;
        end else begin
            NPU_done  <= 1'b0;
            run_pulse <= 1'b0;
            if (running) begin
                if (all_done && !run_pulse) begin
                    running  <= 1'b0;
                    NPU_out  <= 32'd0;
                    NPU_done <= 1'b1;
                end
            end else if (ew_running) begin
                if (ew_done) begin
                    ew_running <= 1'b0;
                    NPU_out    <= 32'd0;
                    NPU_done   <= 1'b1;
                end
            end else if (sm_running) begin
                if (sm_done) begin
                    sm_running <= 1'b0;
                    NPU_out    <= sm_result;
                    NPU_done   <= 1'b1;
                end
            end else if (cp_running) begin
                if (cp_done) begin
                    cp_running <= 1'b0;
                    NPU_out    <= 32'd0;
                    NPU_done   <= 1'b1;
                end
            end else if (NPU_start) begin
                NPU_out <= 32'd0;
                if (funct3_i[2:0] == FUNCT3_GEMM) begin
                    case (funct7_i[2:0])
                        3'd0: begin cfg_a <= rs1_i; cfg_lda <= rs2_i; NPU_done <= 1'b1; end
                        3'd1: begin cfg_b <= rs1_i; cfg_ldb <= rs2_i; NPU_done <= 1'b1; end
                        3'd2: begin cfg_c <= rs1_i; cfg_ldc <= rs2_i; NPU_done <= 1'b1; end
                        3'd3: begin
                            cfg_m <= rs1_i[7:0]; cfg_n <= rs1_i[31:16]; cfg_k <= rs2_i[11:0];
                            cfg_nr <= (rs2_i[27:16] == 12'd0) ? rs1_i[31:16] : {4'd0, rs2_i[27:16]};
                            NPU_done <= 1'b1;
                        end
                        3'd4: begin
                            cfg_aoff <= rs1_i[15:0];  cfg_boff <= rs1_i[31:16];
                            cfg_ooff <= rs2_i[15:0];  cfg_amin <= rs2_i[23:16];
                            cfg_amax <= rs2_i[31:24];
                            NPU_done <= 1'b1;
                        end
                        3'd5: begin
                            cfg_mult <= rs1_i;
                            cfg_ls   <= rs2_i[31] ? 5'd0 : rs2_i[4:0];
                            cfg_rs   <= rs2_i[31] ? (5'd0 - rs2_i[4:0]) : 5'd0;
                            NPU_done <= 1'b1;
                        end
                        3'd6: begin cfg_bias <= rs1_i; NPU_done <= 1'b1; end
                        default: begin           // RUN
                            running   <= 1'b1;
                            run_pulse <= 1'b1;
                        end
                    endcase
                end else if (funct3_i[2:0] == FUNCT3_EW) begin
                    if (funct7_i[2:0] == 3'd7) ew_running <= 1'b1;   // RUN
                    else NPU_done <= 1'b1;                           // config write
                end else if (funct3_i[2:0] == FUNCT3_SM) begin
                    sm_running <= 1'b1;                              // every SM command
                end else if (funct3_i[2:0] == FUNCT3_CP) begin
                    if (funct7_i[2:1] == 2'b11) cp_running <= 1'b1;  // RUN (7) / RUN_SUM (6)
                    else NPU_done <= 1'b1;                           // config write
                end else if (funct3_i[2:0] == 3'd0) begin
                    // template example op kept for platform tests
                    NPU_out  <= rs1_i + rs2_i + funct7_i;
                    NPU_done <= 1'b1;
                end else begin
                    NPU_done <= 1'b1;
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // On-chip buffers
    // ------------------------------------------------------------------
    // Write port (DMA reader)
    reg                rd_we_a;
    reg  [TMI_W-1:0]   rd_bank_a;
    reg  [AADDR_W-1:0] rd_addr_a;
    reg                rd_we_b;
    reg  [TNI_W-1:0]   rd_bank_b;
    reg  [KW_W:0]      rd_addr_b;      // {set, kw}
    reg  [31:0]        rd_wdata;

    // Read port (compute)
    wire               stall;          // tile capture blocked (see compute)
    reg  [AADDR_W-1:0] cp_addr_a;
    reg  [KW_W:0]      cp_addr_b;
    reg                cp_re;
    wire [31:0]        a_dout [0:TM-1];
    wire [31:0]        b_dout [0:TN-1];

    genvar gi;
    generate
        for (gi = 0; gi < TM; gi = gi + 1) begin : g_abank
            (* ram_style = "block" *) reg [31:0] mem [0:ADEPTH-1];
            reg [31:0] dout;
            always @(posedge clk) begin
                if (rd_we_a && rd_bank_a == gi) mem[rd_addr_a] <= rd_wdata;
                if (cp_re && !stall) dout <= mem[cp_addr_a];
            end
            assign a_dout[gi] = dout;
        end
        for (gi = 0; gi < TN; gi = gi + 1) begin : g_bbank
            (* ram_style = "block" *) reg [31:0] mem [0:2*MAXKW-1];
            reg [31:0] dout;
            always @(posedge clk) begin
                if (rd_we_b && rd_bank_b == gi) mem[rd_addr_b] <= rd_wdata;
                if (cp_re && !stall) dout <= mem[cp_addr_b];
            end
            assign b_dout[gi] = dout;
        end
    endgenerate

    // Bias registers, one set per B buffer
    reg signed [31:0] bias_r [0:1][0:TN-1];
    reg                rd_we_bias;
    reg                rd_bias_set;
    reg  [TNI_W-1:0]   rd_bias_idx;
    integer bi, bj;
    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            for (bi = 0; bi < 2; bi = bi + 1)
                for (bj = 0; bj < TN; bj = bj + 1) bias_r[bi][bj] <= 32'sd0;
        end else if (rd_we_bias) begin
            bias_r[rd_bias_set][rd_bias_idx] <= rd_wdata;
        end
    end

    // Ping-pong status of the B buffer sets
    reg [1:0]  set_full;         // set loaded and not yet consumed
    reg [12:0] set_tile [0:1];   // tile index held by each set
    wire       rd_set_done;      // reader finished filling a set
    reg        rd_cur_set;
    reg [12:0] rd_t;             // tile index being loaded
    reg        rd_done_set;      // set / tile reported by rd_set_done
    reg [12:0] rd_done_tile;
    wire       cp_set_release;   // compute finished with a set
    wire       cp_rel_set;

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            set_full <= 2'b00; set_tile[0] <= 0; set_tile[1] <= 0;
        end else if (run_pulse) set_full <= 2'b00;
        else begin
            if (rd_set_done) begin
                set_full[rd_done_set] <= 1'b1;
                set_tile[rd_done_set] <= rd_done_tile;
            end
            if (cp_set_release) set_full[cp_rel_set] <= 1'b0;
        end
    end

    // ------------------------------------------------------------------
    // DMA reader (AR / R): A rows, then per tile: TN B rows + bias
    // ------------------------------------------------------------------
    localparam [2:0] RS_IDLE = 3'd0, RS_AR = 3'd2, RS_R = 3'd3,
                     RS_NEXT = 3'd4, RS_WAIT = 3'd5, RS_DONE = 3'd6, RS_TAIL = 3'd7,
                     RS_SETUP = 3'd1;
    localparam [1:0] JOB_A = 2'd0, JOB_B = 2'd1, JOB_BIAS = 2'd2;

    reg [2:0]  rs;
    reg [1:0]  job;
    reg [7:0]  rd_m;              // A row
    reg [TNI_W-1:0] rd_j;         // B row within tile
    reg [31:0] rd_row_base;       // address of B row 0 of current tile
    reg [31:0] rd_addr;           // current burst address
    reg [10:0] rd_rem;            // words remaining in this row job
    reg [KW_W:0] rd_ptr;          // word index within the row job
    reg [7:0]  rd_beat;
    reg        rd_set_done_r;
    assign rd_set_done = rd_set_done_r;
    // A / B rows may start at any byte: the row is read as aligned words and
    // each stored word is the funnel shift of two beats; bytes past K in the
    // last word are replaced by -offset so they contribute 0 to the dot.
    reg [1:0]  rd_off;            // row start byte offset
    reg        rd_tail;           // one more word after the last beat
    reg [31:0] rd_prev;           // previous beat of this row
    reg [31:0] rd_row_start;      // byte address of the row being set up
    wire [12:0] rw_sum = {11'd0, rd_row_start[1:0]} + {1'b0, cfg_k} + 13'd3;
    function [31:0] funnel(input [31:0] w0, input [31:0] w1, input [1:0] sh);
        case (sh)
            2'd0: funnel = w0;
            2'd1: funnel = {w1[7:0],  w0[31:8]};
            2'd2: funnel = {w1[15:0], w0[31:16]};
            default: funnel = {w1[23:0], w0[31:24]};
        endcase
    endfunction
    function [31:0] kpad(input [31:0] w, input [1:0] tail, input [7:0] pad);
        begin
            kpad = w;
            if (tail != 2'd0) begin
                if (tail <= 2'd1) kpad[15:8]  = pad;
                if (tail <= 2'd2) kpad[23:16] = pad;
                kpad[31:24] = pad;
            end
        end
    endfunction
    wire [31:0]   rd_fun  = (rd_off == 2'd0) ? M_AXI_RDATA : funnel(rd_prev, M_AXI_RDATA, rd_off);
    wire [KW_W:0] rd_widx = (rd_off == 2'd0) ? rd_ptr : rd_ptr - 1'b1;
    wire          rd_wen  = (rd_off == 2'd0) || (rd_ptr != 0);
    wire [7:0]    rd_pad  = (job == JOB_A) ? pad_a : pad_b;
    wire [31:0]   rd_word = (rd_widx == kw_total - 1'b1) ? kpad(rd_fun, k_tail, rd_pad) : rd_fun;
    wire [31:0]   rd_tword = kpad(funnel(rd_prev, 32'd0, rd_off), k_tail, rd_pad);

    wire g_rready = (rs == RS_R);

    wire [10:0] words_to_4k = (rd_addr[11:2] == 10'd0) ? 11'd1024
                                                       : {1'b0, (10'd0 - rd_addr[11:2])};
    // up to 256-beat bursts (AXI4 INCR limit): one DDR latency per KB, not per 256 B
    wire [10:0] cap256      = (words_to_4k > 11'd256) ? 11'd256 : words_to_4k;
    wire [10:0] burst_words = (rd_rem < cap256) ? rd_rem : cap256;

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            rs <= RS_IDLE; job <= JOB_A; rd_m <= 0; rd_j <= 0; rd_t <= 0;
            rd_row_base <= 0; rd_addr <= 0; rd_rem <= 0; rd_ptr <= 0; rd_beat <= 0;
            g_arvalid <= 1'b0; g_araddr <= 0; ar_len_r <= 0;
            rd_we_a <= 0; rd_we_b <= 0; rd_we_bias <= 0; rd_wdata <= 0;
            rd_bank_a <= 0; rd_addr_a <= 0; rd_bank_b <= 0; rd_addr_b <= 0;
            rd_bias_set <= 0; rd_bias_idx <= 0; rd_cur_set <= 0; rd_set_done_r <= 0;
            rd_done_set <= 0; rd_done_tile <= 0;
            rd_off <= 0; rd_tail <= 0; rd_prev <= 0; rd_row_start <= 0;
        end else begin
            rd_we_a <= 1'b0; rd_we_b <= 1'b0; rd_we_bias <= 1'b0;
            rd_set_done_r <= 1'b0;
            case (rs)
                RS_IDLE: if (run_pulse) begin
                    job <= JOB_A; rd_m <= 0; rd_t <= 0; rd_cur_set <= 0;
                    rd_row_start <= cfg_a; rd_ptr <= 0;
                    rs <= RS_SETUP;
                end
                RS_SETUP: begin
                    // rd_row_start is valid: aligned start, word count, tail
                    rd_addr <= {rd_row_start[31:2], 2'b00};
                    rd_off  <= rd_row_start[1:0];
                    rd_rem  <= rw_sum[12:2];
                    rd_tail <= (rd_row_start[1:0] != 2'd0) && (rw_sum[12:2] == {1'b0, kw_total});
                    rd_ptr  <= 0;
                    rs <= RS_AR;
                end
                RS_AR: begin
                    if (!g_arvalid) begin
                        g_arvalid <= 1'b1;
                        g_araddr  <= rd_addr;
                        ar_len_r      <= burst_words[7:0] - 8'd1;
                    end else if (M_AXI_ARREADY) begin
                        g_arvalid <= 1'b0;
                        rd_addr <= rd_addr + {burst_words, 2'b00};
                        rd_rem  <= rd_rem - burst_words;
                        rd_beat <= 0;
                        rs <= RS_R;
                    end
                end
                RS_R: if (M_AXI_RVALID) begin
                    rd_prev <= M_AXI_RDATA;
                    case (job)
                        JOB_A: begin
                            rd_wdata  <= rd_word;
                            rd_we_a   <= rd_wen;
                            rd_bank_a <= rd_m[TMI_W-1:0];
                            rd_addr_a <= {rd_m[TMI_W +: SLOT_W], rd_widx[KW_W-1:0]};
                        end
                        JOB_B: begin
                            rd_wdata  <= rd_word;
                            rd_we_b   <= rd_wen;
                            rd_bank_b <= rd_j;
                            rd_addr_b <= {rd_cur_set, rd_widx[KW_W-1:0]};
                        end
                        default: begin
                            rd_wdata    <= M_AXI_RDATA;
                            rd_we_bias  <= 1'b1;
                            rd_bias_set <= rd_cur_set;
                            rd_bias_idx <= rd_ptr[TNI_W-1:0];
                        end
                    endcase
                    rd_ptr  <= rd_ptr + 1'b1;
                    rd_beat <= rd_beat + 1'b1;
                    if (M_AXI_RLAST)
                        rs <= (rd_rem != 0) ? RS_AR : (job != JOB_BIAS && rd_tail) ? RS_TAIL : RS_NEXT;
                end
                RS_TAIL: begin
                    // last word of a row whose bytes ended inside the last beat
                    rd_wdata <= rd_tword;
                    if (job == JOB_A) begin
                        rd_we_a   <= 1'b1;
                        rd_bank_a <= rd_m[TMI_W-1:0];
                        rd_addr_a <= {rd_m[TMI_W +: SLOT_W], rd_widx[KW_W-1:0]};
                    end else begin
                        rd_we_b   <= 1'b1;
                        rd_bank_b <= rd_j;
                        rd_addr_b <= {rd_cur_set, rd_widx[KW_W-1:0]};
                    end
                    rs <= RS_NEXT;
                end
                RS_NEXT: begin
                    // pick the next row job
                    rd_ptr <= 0;
                    case (job)
                        JOB_A: begin
                            if (rd_m + 1 < cfg_m) begin
                                rd_m <= rd_m + 1'b1;
                                rd_row_start <= cfg_a + (rd_m + 1) * cfg_lda[15:0];
                                rs <= RS_SETUP;
                            end else begin
                                rd_row_base <= cfg_b;
                                rs <= RS_WAIT;   // start tile 0
                            end
                        end
                        JOB_B: begin
                            if (rd_j != TN - 1) begin
                                rd_j <= rd_j + 1'b1;
                                rd_row_start <= rd_row_base + (rd_j + 1) * cfg_ldb[15:0];
                                rs <= RS_SETUP;
                            end else if (cfg_bias != 32'd0) begin
                                job <= JOB_BIAS;
                                rd_addr <= cfg_bias + {rd_t, 2'b00} * TN;  // t*TN*4
                                rd_rem <= TN;
                                rd_off <= 2'd0; rd_tail <= 1'b0;
                                rs <= RS_AR;
                            end else begin
                                rs <= RS_DONE;   // tile complete
                            end
                        end
                        default: rs <= RS_DONE;
                    endcase
                end
                RS_DONE: begin
                    // finished one B tile
                    rd_set_done_r <= 1'b1;
                    rd_done_set   <= rd_cur_set;
                    rd_done_tile  <= rd_t;
                    if (rd_t + 1 < nt_total) begin
                        rd_t <= rd_t + 1'b1;
                        rd_cur_set <= ~rd_cur_set;
                        rd_row_base <= rd_row_base + TN * cfg_ldb[15:0];
                        rs <= RS_WAIT;
                    end else begin
                        rs <= RS_IDLE;
                    end
                end
                RS_WAIT: begin
                    // wait until the target set is free, then load tile rd_t
                    if (!set_full[rd_cur_set] && !rd_set_done_r) begin
                        job <= JOB_B; rd_j <= 0;
                        rd_row_start <= rd_row_base;
                        rs <= RS_SETUP;
                    end
                end
                default: rs <= RS_IDLE;
            endcase
        end
    end
    wire rd_busy = (rs != RS_IDLE);

    // ------------------------------------------------------------------
    // Compute: issue -> BRAM -> offset add -> multiply -> accumulate
    // ------------------------------------------------------------------
    reg        cp_active;      // RUN computing
    reg [12:0] cp_t;           // tile
    reg [7:0]  cp_mt;          // m-tile
    reg [KW_W:0] cp_kw;        // word index
    reg        cp_in_tile;     // issuing beats for (cp_t, cp_mt)

    // pipeline valid / tags: p = address registered, s1 = BRAM data out,
    // s2 = offset add, s3 = products
    reg p_v, p_first, p_last, p_tlast, p_set;
    reg [7:0]  p_mt;
    reg [12:0] p_t;
    reg s1_v, s2_v, s3_v;
    reg s1_first, s2_first, s3_first;
    reg s1_last,  s2_last,  s3_last;
    reg [7:0]  s1_mt, s2_mt, s3_mt;
    reg [12:0] s1_t,  s2_t,  s3_t;
    reg        s1_set, s2_set, s3_set;
    reg        s1_tlast, s2_tlast, s3_tlast;   // last m-tile of a tile

    reg signed [9:0]  a_ext [0:TM-1][0:3];
    reg signed [9:0]  b_ext [0:TN-1][0:3];
    // 4-lane dot product. The 128 PE multipliers go to DSP48 slices (the
    // device has 240, the SoC uses ~20 elsewhere) instead of ~12K fabric LUTs,
    // which keeps the CPU's critical paths routable at 65 MHz.
    (* use_dsp = "yes" *) reg signed [21:0] psum  [0:TM-1][0:TN-1];
    reg signed [31:0] acc   [0:TM-1][0:TN-1];

    // tile capture (shadow) for the requant / writeback stage
    reg               sh_busy;
    reg signed [31:0] sh_acc  [0:TM-1][0:TN-1];
    reg signed [31:0] sh_bias [0:TN-1];
    reg [7:0]         sh_mt;
    reg [12:0]        sh_t;

    assign stall = s3_v && s3_last && sh_busy;  // capture would overwrite
    wire cap_fire = s3_v && s3_last && !sh_busy;
    assign cp_set_release = cap_fire && s3_tlast;
    assign cp_rel_set     = s3_set;

    wire issue = cp_in_tile && !stall;

    integer i, j, l;
    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            cp_active <= 0; cp_t <= 0; cp_mt <= 0; cp_kw <= 0; cp_in_tile <= 0;
            cp_re <= 0; cp_addr_a <= 0; cp_addr_b <= 0;
            p_v <= 0; p_first <= 0; p_last <= 0; p_tlast <= 0; p_set <= 0; p_mt <= 0; p_t <= 0;
            s1_v <= 0; s2_v <= 0; s3_v <= 0;
            s1_first <= 0; s2_first <= 0; s3_first <= 0;
            s1_last <= 0; s2_last <= 0; s3_last <= 0;
            s1_tlast <= 0; s2_tlast <= 0; s3_tlast <= 0;
            s1_mt <= 0; s2_mt <= 0; s3_mt <= 0; s1_t <= 0; s2_t <= 0; s3_t <= 0;
            s1_set <= 0; s2_set <= 0; s3_set <= 0;
        end else begin
            if (run_pulse) begin
                cp_active <= 1'b1; cp_t <= 0; cp_mt <= 0; cp_kw <= 0; cp_in_tile <= 0;
            end else if (!stall) begin
                // ---- stage 0: issue BRAM reads ----
                cp_re <= 1'b0;
                p_v   <= 1'b0;
                if (cp_active && !cp_in_tile) begin
                    if (cp_t == nt_total) begin
                        cp_active <= 1'b0;
                    end else if (set_full[cp_t[0]] && set_tile[cp_t[0]] == cp_t) begin
                        cp_in_tile <= 1'b1;   // tile data ready
                        cp_kw <= 0;
                    end
                end else if (cp_in_tile) begin
                    cp_re     <= 1'b1;
                    cp_addr_a <= {cp_mt[SLOT_W-1:0], cp_kw[KW_W-1:0]};
                    cp_addr_b <= {cp_t[0], cp_kw[KW_W-1:0]};
                    p_v       <= 1'b1;
                    p_first   <= (cp_kw == 0);
                    p_last    <= (cp_kw == kw_total - 1);
                    p_tlast   <= (cp_kw == kw_total - 1) && (cp_mt == mt_total - 1);
                    p_mt      <= cp_mt;
                    p_t       <= cp_t;
                    p_set     <= cp_t[0];
                    if (cp_kw == kw_total - 1) begin
                        cp_kw <= 0;
                        if (cp_mt == mt_total - 1) begin
                            cp_mt <= 0;
                            cp_t  <= cp_t + 1'b1;
                            cp_in_tile <= 1'b0;   // re-check readiness of next set
                        end else begin
                            cp_mt <= cp_mt + 1'b1;
                        end
                    end else begin
                        cp_kw <= cp_kw + 1'b1;
                    end
                end
                // ---- p -> s1: BRAM read in flight ----
                s1_v <= p_v; s1_first <= p_first; s1_last <= p_last;
                s1_tlast <= p_tlast; s1_mt <= p_mt; s1_t <= p_t; s1_set <= p_set;
                // ---- stage 1 -> 2: offset add (BRAM data valid at s1) ----
                s2_v <= s1_v; s2_first <= s1_first; s2_last <= s1_last;
                s2_tlast <= s1_tlast; s2_mt <= s1_mt; s2_t <= s1_t; s2_set <= s1_set;
                for (i = 0; i < TM; i = i + 1)
                    for (l = 0; l < 4; l = l + 1)
                        a_ext[i][l] <= $signed(a_dout[i][8*l +: 8]) + $signed(cfg_aoff[9:0]);
                for (j = 0; j < TN; j = j + 1)
                    for (l = 0; l < 4; l = l + 1)
                        b_ext[j][l] <= $signed(b_dout[j][8*l +: 8]) + $signed(cfg_boff[9:0]);
                // ---- stage 2 -> 3: 4-lane products ----
                s3_v <= s2_v; s3_first <= s2_first; s3_last <= s2_last;
                s3_tlast <= s2_tlast; s3_mt <= s2_mt; s3_t <= s2_t; s3_set <= s2_set;
                for (i = 0; i < TM; i = i + 1)
                    for (j = 0; j < TN; j = j + 1)
                        psum[i][j] <= a_ext[i][0] * b_ext[j][0] + a_ext[i][1] * b_ext[j][1]
                                    + a_ext[i][2] * b_ext[j][2] + a_ext[i][3] * b_ext[j][3];
                // ---- stage 3: accumulate ----
                if (s3_v) begin
                    for (i = 0; i < TM; i = i + 1)
                        for (j = 0; j < TN; j = j + 1)
                            acc[i][j] <= (s3_first ? 32'sd0 : acc[i][j]) + psum[i][j];
                end
            end
        end
    end

    // capture finished tile (acc + this beat's psum) into the shadow
    reg sh_release;
    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            sh_busy <= 1'b0; sh_mt <= 0; sh_t <= 0;
        end else begin
            if (cap_fire) begin
                sh_busy <= 1'b1;
                sh_mt <= s3_mt;
                sh_t  <= s3_t;
            end else if (sh_release) begin
                sh_busy <= 1'b0;
            end
        end
    end
    always @(posedge clk) begin
        if (cap_fire) begin
            for (i = 0; i < TM; i = i + 1)
                for (j = 0; j < TN; j = j + 1)
                    sh_acc[i][j] <= (s3_first ? 32'sd0 : acc[i][j]) + psum[i][j];
            for (j = 0; j < TN; j = j + 1)
                sh_bias[j] <= (cfg_bias != 32'd0) ? bias_r[s3_set][j] : 32'sd0;
        end
    end

    // ------------------------------------------------------------------
    // Requant pipeline: one element per cycle from the shadow
    // ------------------------------------------------------------------
    localparam FIFO_D = 16;
    reg  [4:0] wf_count;          // output-row FIFO occupancy
    reg  [3:0] rows_in_flight;    // rows inside the requant pipeline

    reg              dr_active;
    reg [TMI_W-1:0]  dr_i;
    reg [TNI_W-1:0]  dr_j;
    wire [7:0] dr_m = {sh_mt[7-TMI_W:0], dr_i};   // sh_mt*TM + dr_i
    wire dr_row_ok  = (wf_count + rows_in_flight) < (FIFO_D - 1);

    // q0: select + bias, q1: left shift, q2/q3: 32x32 multiply, q4: SRDHM,
    // q5: rounding divide, q6: offset + clamp
    reg q0_v, q1_v, q2_v, q3_v, q4_v, q5_v, q6_v;
    reg q0_eor, q1_eor, q2_eor, q3_eor, q4_eor, q5_eor, q6_eor;  // end of row
    reg q0_wr, q1_wr, q2_wr, q3_wr, q4_wr, q5_wr, q6_wr;         // row m < M
    reg [31:0] q0_addr, q1_addr, q2_addr, q3_addr, q4_addr, q5_addr, q6_addr;
    reg [3:0]  q0_nv, q1_nv, q2_nv, q3_nv, q4_nv, q5_nv, q6_nv;   // valid bytes (1..TN)
    wire [16:0] sh_col  = sh_t * TN;                                // first column of the tile
    wire [16:0] nr_left = {1'b0, cfg_nr} - sh_col;                  // cfg_nr - t*TN
    reg signed [31:0] q0_x, q1_x;
    reg signed [63:0] q2_p, q3_p;
    reg signed [31:0] q4_s, q5_r;
    reg        [7:0]  q6_b;

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            dr_active <= 0; dr_i <= 0; dr_j <= 0; sh_release <= 0;
            {q0_v, q1_v, q2_v, q3_v, q4_v, q5_v, q6_v} <= 0;
            {q0_eor, q1_eor, q2_eor, q3_eor, q4_eor, q5_eor, q6_eor} <= 0;
        end else begin
            sh_release <= 1'b0;
            q0_v <= 1'b0;
            if (!dr_active) begin
                if (sh_busy && !sh_release) begin
                    dr_active <= 1'b1; dr_i <= 0; dr_j <= 0;
                end
            end else if (dr_j != 0 || dr_row_ok) begin
                q0_v    <= 1'b1;
                q0_x    <= sh_acc[dr_i][dr_j] + sh_bias[dr_j];
                q0_eor  <= (dr_j == TN - 1);
                q0_wr   <= (dr_m < cfg_m);
                q0_addr <= cfg_c + dr_m * cfg_ldc[15:0] + {15'd0, sh_col};   // + t*TN
                q0_nv   <= (nr_left >= TN) ? TN : nr_left[3:0];
                if (dr_j == TN - 1) begin
                    dr_j <= 0;
                    if (dr_i == TM - 1) begin
                        dr_active  <= 1'b0;
                        sh_release <= 1'b1;
                    end else begin
                        dr_i <= dr_i + 1'b1;
                    end
                end else begin
                    dr_j <= dr_j + 1'b1;
                end
            end
            // q1: left shift (wrapping, like the int32 multiply in TFLM)
            q1_v <= q0_v; q1_eor <= q0_eor; q1_wr <= q0_wr; q1_addr <= q0_addr; q1_nv <= q0_nv;
            q1_x <= q0_x <<< cfg_ls;
            // q2/q3: 64-bit product (two register stages for DSP inference)
            q2_v <= q1_v; q2_eor <= q1_eor; q2_wr <= q1_wr; q2_addr <= q1_addr; q2_nv <= q1_nv;
            q2_p <= q1_x * cfg_mult;
            q3_v <= q2_v; q3_eor <= q2_eor; q3_wr <= q2_wr; q3_addr <= q2_addr; q3_nv <= q2_nv;
            q3_p <= q2_p;
            // q4: SaturatingRoundingDoublingHighMul: (p + nudge) / 2^31, trunc toward 0
            q4_v <= q3_v; q4_eor <= q3_eor; q4_wr <= q3_wr; q4_addr <= q3_addr; q4_nv <= q3_nv;
            begin : srdhm
                reg signed [63:0] s;
                s = q3_p + (q3_p[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824);
                s = s + (s[63] ? 64'sd2147483647 : 64'sd0);
                q4_s <= s[62:31];
            end
            // q5: RoundingDivideByPOT(q4_s, rs)
            q5_v <= q4_v; q5_eor <= q4_eor; q5_wr <= q4_wr; q5_addr <= q4_addr; q5_nv <= q4_nv;
            begin : rdbpot
                reg signed [31:0] mask, rem, thr;
                mask = (32'sd1 <<< cfg_rs) - 32'sd1;
                rem  = q4_s & mask;
                thr  = (mask >>> 1) + (q4_s[31] ? 32'sd1 : 32'sd0);
                q5_r <= (q4_s >>> cfg_rs) + ((rem > thr) ? 32'sd1 : 32'sd0);
            end
            // q6: output offset + clamp
            q6_v <= q5_v; q6_eor <= q5_eor; q6_wr <= q5_wr; q6_addr <= q5_addr; q6_nv <= q5_nv;
            begin : clampv
                reg signed [31:0] v;
                v = q5_r + cfg_ooff;
                if (v < cfg_amin) v = cfg_amin;
                if (v > cfg_amax) v = cfg_amax;
                q6_b <= v[7:0];
            end
        end
    end

    // rows in the requant pipeline (counted from the first element issue to
    // the FIFO push) so the FIFO never overflows
    wire rif_inc = dr_active && (dr_j == 0) && dr_row_ok;
    wire rif_dec = q6_v && q6_eor;
    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) rows_in_flight <= 0;
        else rows_in_flight <= rows_in_flight + (rif_inc ? 4'd1 : 4'd0) - (rif_dec ? 4'd1 : 4'd0);
    end

    // ------------------------------------------------------------------
    // Row packer + output FIFO
    // ------------------------------------------------------------------
    reg [8*TN-1:0] pk_data;
    reg [TNI_W-1:0] pk_cnt;
    reg [31:0]     wf_addr [0:FIFO_D-1];
    reg [8*TN-1:0] wf_data [0:FIFO_D-1];
    reg            wf_wr   [0:FIFO_D-1];
    reg [3:0]      wf_nv   [0:FIFO_D-1];
    reg [3:0]      wf_wp, wf_rp;
    wire           wf_push = q6_v && q6_eor;
    wire           wf_pop;

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            pk_data <= 0; pk_cnt <= 0; wf_wp <= 0; wf_rp <= 0; wf_count <= 0;
        end else begin
            if (q6_v) begin
                pk_data[8*pk_cnt +: 8] <= q6_b;
                pk_cnt <= q6_eor ? {TNI_W{1'b0}} : pk_cnt + 1'b1;
            end
            if (wf_push) begin
                wf_addr[wf_wp] <= q6_addr;
                wf_data[wf_wp] <= {q6_b, pk_data[8*(TN-1)-1:0]};
                wf_wr[wf_wp]   <= q6_wr;
                wf_nv[wf_wp]   <= q6_nv;
                wf_wp <= wf_wp + 1'b1;
            end
            if (wf_pop) wf_rp <= wf_rp + 1'b1;
            wf_count <= wf_count + (wf_push ? 5'd1 : 5'd0) - (wf_pop ? 5'd1 : 5'd0);
        end
    end

    // ------------------------------------------------------------------
    // AXI writer: one TN-byte burst per output row
    // ------------------------------------------------------------------
    // One output row segment = nv bytes (nv <= TN; columns >= N are masked)
    // at any byte address: up to WB aligned words with byte strobes, split
    // into two bursts if it would cross a 4 KiB boundary.
    // Writes are posted: the next segment's AW is issued without waiting for
    // the previous B response (up to B_MAX outstanding, same AXI ID, so the
    // interconnect keeps them in order). RUN completes only when every B
    // response has arrived (b_pend == 0 in all_done). Segments never share
    // a byte; two segments of one row can share a word only with disjoint
    // strobes, and they are a whole m-tile loop apart.
    localparam B_MAX = 8;
    reg [3:0] b_pend;             // GEMM write bursts awaiting their B response
    localparam [2:0] WS_IDLE = 3'd0, WS_AW = 3'd1, WS_W = 3'd2, WS_B = 3'd3, WS_AW2 = 3'd4;
    reg [2:0] ws;
    localparam WB = (TN + 6) / 4;  // max beats of one segment (3 at any offset)
    reg [32*WB-1:0] w_data;       // segment shifted to its byte lane
    reg [4*WB-1:0]  w_strb;
    reg [2:0]  w_k;               // beat index into w_data
    reg [2:0]  w_left;            // beats not yet written
    reg [2:0]  w_blen;            // beats in the current burst
    reg [31:0] w_base;            // word address of the current burst
    reg [2:0]  w_beat;
    reg ws_pop;
    assign wf_pop = ws_pop;

    wire [31:0] wq_addr = wf_addr[wf_rp];
    wire [3:0]  wq_nv   = wf_nv[wf_rp];
    wire [4:0]  wq_tot  = ({3'd0, wq_addr[1:0]} + {1'b0, wq_nv} + 5'd3) >> 2;    // 1..WB beats
    // beats that fit before the next 4 KiB boundary (>= 1)
    function [2:0] fit4k(input [31:0] base, input [2:0] n);
        reg [10:0] w2b;
        begin
            w2b = 11'd1024 - {1'b0, base[11:2]};
            fit4k = (w2b < {8'd0, n}) ? w2b[2:0] : n;
        end
    endfunction

    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) begin
            ws <= WS_IDLE; ws_pop <= 0; w_data <= 0; w_strb <= 0; w_k <= 0; w_left <= 0;
            w_blen <= 0; w_base <= 0; w_beat <= 0;
            g_awvalid <= 0; g_awaddr <= 0; g_awlen <= 0;
            g_wvalid <= 0; g_wdata <= 0; g_wstrb <= 0; g_wlast <= 0;
        end else begin
            ws_pop <= 1'b0;
            case (ws)
                WS_IDLE: if (wf_count != 0 && !ws_pop && b_pend < B_MAX - 1) begin
                    ws_pop <= 1'b1;
                    if (wf_wr[wf_rp]) begin
                        w_data <= {{(32*WB-8*TN){1'b0}}, wf_data[wf_rp]} << {wq_addr[1:0], 3'b000};
                        w_strb <= (({{(4*WB-1){1'b0}}, 1'b1} << wq_nv) - 1'b1) << wq_addr[1:0];
                        w_k    <= 0;
                        w_left <= wq_tot[2:0];
                        w_base <= {wq_addr[31:2], 2'b00};
                        w_blen <= fit4k({wq_addr[31:2], 2'b00}, wq_tot[2:0]);
                        g_awvalid <= 1'b1;
                        g_awaddr  <= {wq_addr[31:2], 2'b00};
                        g_awlen   <= {5'd0, fit4k({wq_addr[31:2], 2'b00}, wq_tot[2:0])} - 8'd1;
                        ws <= WS_AW;
                    end
                end
                WS_AW2: begin   // second burst after a 4 KiB split
                    g_awvalid <= 1'b1;
                    g_awaddr  <= w_base;
                    g_awlen   <= {5'd0, w_left} - 8'd1;
                    w_blen    <= w_left;
                    ws <= WS_AW;
                end
                WS_AW: if (M_AXI_AWREADY) begin
                    g_awvalid <= 1'b0;
                    g_wvalid  <= 1'b1;
                    g_wdata   <= w_data[32*w_k +: 32];
                    g_wstrb   <= w_strb[4*w_k +: 4];
                    g_wlast   <= (w_blen == 3'd1);
                    w_beat <= 3'd1;
                    w_k    <= w_k + 1'b1;
                    ws <= WS_W;
                end
                WS_W: if (M_AXI_WREADY) begin
                    if (g_wlast) begin
                        g_wvalid <= 1'b0;
                        g_wlast  <= 1'b0;
                        // posted: do not wait for B (counted in b_pend)
                        w_base <= w_base + {27'd0, w_blen, 2'b00};
                        w_left <= w_left - w_blen;
                        ws <= (w_left == w_blen) ? WS_IDLE : WS_AW2;
                    end else begin
                        g_wdata <= w_data[32*w_k +: 32];
                        g_wstrb <= w_strb[4*w_k +: 4];
                        g_wlast <= (w_beat == w_blen - 3'd1);
                        w_beat  <= w_beat + 1'b1;
                        w_k     <= w_k + 1'b1;
                    end
                end
                default: ws <= WS_IDLE;
            endcase
        end
    end

    // outstanding GEMM write bursts: +1 at the last W beat, -1 per B response
    // (only the GEMM engine writes while running; BREADY is tied high)
    wire b_inc = running && g_wvalid && g_wlast && M_AXI_WREADY;
    wire b_dec = running && M_AXI_BVALID;
    always @(posedge clk or negedge rst_n_l) begin
        if (!rst_n_l) b_pend <= 4'd0;
        else b_pend <= b_pend + (b_inc ? 4'd1 : 4'd0) - (b_dec ? 4'd1 : 4'd0);
    end


    // ------------------------------------------------------------------
    // Element-wise engine (funct3 = 4) and AXI master sharing. Only one
    // engine runs at a time (the CPU blocks on RUN), so a plain mux on
    // ew_running selects the driver; the idle engine keeps its VALIDs low.
    // ------------------------------------------------------------------
    wire idle_cmd = NPU_start && !running && !ew_running && !sm_running && !cp_running;
    wire ew_cmd   = idle_cmd && (funct3_i[2:0] == FUNCT3_EW);
    wire sm_cmd   = idle_cmd && (funct3_i[2:0] == FUNCT3_SM);
    wire cp_cmd   = idle_cmd && (funct3_i[2:0] == FUNCT3_CP);
    wire [31:0] e_araddr, e_awaddr, e_wdata;
    wire [7:0]  e_arlen, e_awlen;
    wire        e_arvalid, e_rready, e_awvalid, e_wlast, e_wvalid;
    NPU_EW u_ew (
        .clk(clk), .rst_n(rst_n_l),
        .cfg_we(ew_cmd && funct7_i[2:0] != 3'd7), .cfg_sel(funct7_i[2:0]),
        .cfg_rs1(rs1_i), .cfg_rs2(rs2_i),
        .start(ew_cmd && funct7_i[2:0] == 3'd7), .done(ew_done),
        .araddr(e_araddr), .arlen(e_arlen), .arvalid(e_arvalid), .arready(M_AXI_ARREADY),
        .rdata(M_AXI_RDATA), .rvalid(M_AXI_RVALID), .rlast(M_AXI_RLAST), .rready(e_rready),
        .awaddr(e_awaddr), .awlen(e_awlen), .awvalid(e_awvalid), .awready(M_AXI_AWREADY),
        .wdata(e_wdata), .wlast(e_wlast), .wvalid(e_wvalid), .wready(M_AXI_WREADY),
        .bvalid(M_AXI_BVALID)
    );
    // softmax row engine (funct3 = 5)
    wire [31:0] s_araddr, s_awaddr, s_wdata;
    wire [7:0]  s_arlen, s_awlen;
    wire [3:0]  s_wstrb;
    wire        s_arvalid, s_rready, s_awvalid, s_wlast, s_wvalid;
    NPU_SM u_sm (
        .clk(clk), .rst_n(rst_n_l),
        .cmd(sm_cmd), .sel(funct7_i[2:0]), .rs1(rs1_i), .rs2(rs2_i),
        .done(sm_done), .result(sm_result),
        .araddr(s_araddr), .arlen(s_arlen), .arvalid(s_arvalid), .arready(M_AXI_ARREADY),
        .rdata(M_AXI_RDATA), .rvalid(M_AXI_RVALID), .rlast(M_AXI_RLAST), .rready(s_rready),
        .awaddr(s_awaddr), .awlen(s_awlen), .awvalid(s_awvalid), .awready(M_AXI_AWREADY),
        .wdata(s_wdata), .wstrb(s_wstrb), .wlast(s_wlast), .wvalid(s_wvalid), .wready(M_AXI_WREADY),
        .bvalid(M_AXI_BVALID)
    );
    // strided copy engine (funct3 = 6)
    wire [31:0] c_araddr, c_awaddr, c_wdata;
    wire [7:0]  c_arlen, c_awlen;
    wire        c_arvalid, c_rready, c_awvalid, c_wlast, c_wvalid;
    NPU_CP u_cp (
        .clk(clk), .rst_n(rst_n_l),
        .cfg_we(cp_cmd && funct7_i[2:1] != 2'b11), .cfg_sel(funct7_i[2:0]),
        .cfg_rs1(rs1_i), .cfg_rs2(rs2_i),
        .start(cp_cmd && funct7_i[2:1] == 2'b11), .done(cp_done),
        .araddr(c_araddr), .arlen(c_arlen), .arvalid(c_arvalid), .arready(M_AXI_ARREADY),
        .rdata(M_AXI_RDATA), .rvalid(M_AXI_RVALID), .rready(c_rready),
        .awaddr(c_awaddr), .awlen(c_awlen), .awvalid(c_awvalid), .awready(M_AXI_AWREADY),
        .wdata(c_wdata), .wlast(c_wlast), .wvalid(c_wvalid), .wready(M_AXI_WREADY),
        .bvalid(M_AXI_BVALID)
    );
    assign M_AXI_ARADDR  = cp_running ? c_araddr  : ew_running ? e_araddr  : sm_running ? s_araddr  : g_araddr;
    assign M_AXI_ARLEN   = cp_running ? c_arlen   : ew_running ? e_arlen   : sm_running ? s_arlen   : ar_len_r;
    assign M_AXI_ARVALID = cp_running ? c_arvalid : ew_running ? e_arvalid : sm_running ? s_arvalid : g_arvalid;
    assign M_AXI_RREADY  = cp_running ? c_rready  : ew_running ? e_rready  : sm_running ? s_rready  : g_rready;
    assign M_AXI_AWADDR  = cp_running ? c_awaddr  : ew_running ? e_awaddr  : sm_running ? s_awaddr  : g_awaddr;
    assign M_AXI_AWLEN   = cp_running ? c_awlen   : ew_running ? e_awlen   : sm_running ? s_awlen   : g_awlen;
    assign M_AXI_AWVALID = cp_running ? c_awvalid : ew_running ? e_awvalid : sm_running ? s_awvalid : g_awvalid;
    assign M_AXI_WDATA   = cp_running ? c_wdata   : ew_running ? e_wdata   : sm_running ? s_wdata   : g_wdata;
    assign M_AXI_WLAST   = cp_running ? c_wlast   : ew_running ? e_wlast   : sm_running ? s_wlast   : g_wlast;
    assign M_AXI_WVALID  = cp_running ? c_wvalid  : ew_running ? e_wvalid  : sm_running ? s_wvalid  : g_wvalid;
    assign M_AXI_WSTRB   = (cp_running || ew_running) ? 4'b1111 : sm_running ? s_wstrb : g_wstrb;

    // ------------------------------------------------------------------
    // Completion
    // ------------------------------------------------------------------
    assign all_done = !rd_busy && !cp_active && !cp_in_tile &&
                      !p_v && !s1_v && !s2_v && !s3_v && !sh_busy && !dr_active &&
                      !q0_v && !q1_v && !q2_v && !q3_v && !q4_v && !q5_v && !q6_v &&
                      (wf_count == 0) && (ws == WS_IDLE) && !ws_pop && (b_pend == 4'd0);
endmodule

//////////////////////////////////////////////////////////////////////////////
// NPU_EW: int8 element-wise engine (ADD / SUB / MUL / SQUARED_DIFFERENCE)
//
// For 0 <= i < N, with c = i % COLS and r = i / COLS:
//   a = A[ia], b = B[ib]   (operand index by mode: FULL i, COL c, ROW r, SCALAR 0)
//   x = T1[a], y = T2[b]   (int32 tables built by software with the exact TFLM
//                           per-input rescale; MUL: offset + value)
//   raw = x + y | x - y | x * y | (x - y)^2          (op 0 / 1 / 2 / 3, int32)
//   C[i] = clamp(MultiplyByQuantizedMultiplier(raw, mult, shift) + out_off,
//                act_min, act_max)
// which is exactly TFLM's int8 ADD / SUB / MUL / SQUARED_DIFFERENCE (see
// Platform/sw/project/fast_ops.cc). The requant stages are the GEMM ones.
//
// Software contract (CUSTOM-0 funct3 = 4):
//   funct7 0: rs1 = A base, rs2 = B base       1: rs1 = C base, rs2 = N
//          2: rs1 = COLS | op<<16 | modeA<<18 | modeB<<20, rs2 = table base
//             (512 words: T1[0..255] then T2[0..255], index = value + 128)
//          3: rs1 = mult, rs2 = shift          4: rs2 = out_off | min<<16 | max<<24
//          5: rs1 = bytes of A buffer, rs2 = bytes of B buffer (non-FULL modes)
//          7: RUN (instruction completes when C is in DDR)
// Rules: N % 4 == 0, C base and FULL operand bases 4-byte aligned, buffer
// lengths <= 2044 bytes; table base 4-byte aligned. Cache coherence is
// handled in software (clean A/B/tables, flush C).
//////////////////////////////////////////////////////////////////////////////
module NPU_EW (
    input clk,
    input rst_n,
    input             cfg_we,
    input      [2:0]  cfg_sel,
    input      [31:0] cfg_rs1,
    input      [31:0] cfg_rs2,
    input             start,
    output reg        done,
    // AXI4 master (shared with the GEMM engine by the NPU top)
    output reg [31:0] araddr,
    output reg [7:0]  arlen,
    output reg        arvalid,
    input             arready,
    input      [31:0] rdata,
    input             rvalid,
    input             rlast,
    output            rready,
    output reg [31:0] awaddr,
    output reg [7:0]  awlen,
    output reg        awvalid,
    input             awready,
    output     [31:0] wdata,
    output reg        wlast,
    output reg        wvalid,
    input             wready,
    input             bvalid
);
    localparam [1:0] M_FULL = 2'd0, M_COL = 2'd1, M_ROW = 2'd2, M_SCALAR = 2'd3;
    localparam CHW = 64;                       // words per chunk

    // ---------------- configuration ----------------
    reg [31:0] c_a, c_b, c_c, c_tab;
    reg [23:0] c_n;
    reg [15:0] c_cols;
    reg [1:0]  c_op, c_ma, c_mb;
    reg [11:0] c_lena, c_lenb;
    reg signed [31:0] c_mult;
    reg [4:0]  c_ls, c_rs;
    reg signed [15:0] c_ooff;
    reg signed [7:0]  c_amin, c_amax;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_a <= 0; c_b <= 0; c_c <= 0; c_tab <= 0; c_n <= 0; c_cols <= 1;
            c_op <= 0; c_ma <= 0; c_mb <= 0; c_lena <= 0; c_lenb <= 0;
            c_mult <= 0; c_ls <= 0; c_rs <= 0; c_ooff <= 0;
            c_amin <= -8'sd128; c_amax <= 8'sd127;
        end else if (cfg_we) begin
            case (cfg_sel)
                3'd0: begin c_a <= cfg_rs1; c_b <= cfg_rs2; end
                3'd1: begin c_c <= cfg_rs1; c_n <= cfg_rs2[23:0]; end
                3'd2: begin
                    c_cols <= cfg_rs1[15:0]; c_op <= cfg_rs1[17:16];
                    c_ma <= cfg_rs1[19:18]; c_mb <= cfg_rs1[21:20]; c_tab <= cfg_rs2;
                end
                3'd3: begin
                    c_mult <= cfg_rs1;
                    c_ls   <= cfg_rs2[31] ? 5'd0 : cfg_rs2[4:0];
                    c_rs   <= cfg_rs2[31] ? (5'd0 - cfg_rs2[4:0]) : 5'd0;
                end
                3'd4: begin c_ooff <= cfg_rs2[15:0]; c_amin <= cfg_rs2[23:16]; c_amax <= cfg_rs2[31:24]; end
                3'd5: begin c_lena <= cfg_rs1[11:0]; c_lenb <= cfg_rs2[11:0]; end
                default: ;
            endcase
        end
    end

    // ---------------- memories ----------------
    // tables (BRAM), operand buffers (BRAM), chunk buffers (LUTRAM).
    // Chunk buffers have two banks (ping-pong, bank = chunk index & 1), so the
    // reader fills chunk k+1 and the writer drains chunk k-1 while chunk k is
    // being computed.
    (* ram_style = "block" *) reg [31:0] t1 [0:255];
    (* ram_style = "block" *) reg [31:0] t2 [0:255];
    (* ram_style = "block" *) reg [31:0] bufa [0:511];
    (* ram_style = "block" *) reg [31:0] bufb [0:511];
    // lane-1 copies for the 2-lane mode (same contents, one read port each)
    (* ram_style = "block" *) reg [31:0] t1b [0:255];
    (* ram_style = "block" *) reg [31:0] t2b [0:255];
    (* ram_style = "block" *) reg [31:0] bufa2 [0:511];
    (* ram_style = "block" *) reg [31:0] bufb2 [0:511];
    (* ram_style = "distributed" *) reg [31:0] cha [0:2*CHW-1];
    (* ram_style = "distributed" *) reg [31:0] chb [0:2*CHW-1];
    (* ram_style = "distributed" *) reg [31:0] cho [0:2*CHW-1];

    // reader write port
    localparam [2:0] D_TAB = 3'd0, D_BUFA = 3'd1, D_BUFB = 3'd2, D_CHA = 3'd3, D_CHB = 3'd4;
    reg [2:0]  rd_dst;
    reg [9:0]  rd_idx;          // word index within the destination
    reg        rd_bank;         // chunk bank for D_CHA / D_CHB
    reg        mw_v;
    reg [2:0]  mw_dst;
    reg [9:0]  mw_idx;
    reg        mw_bank;
    reg [31:0] mw_data;
    always @(posedge clk) begin
        if (mw_v) begin
            case (mw_dst)
                D_TAB:  if (!mw_idx[8]) begin
                            t1[mw_idx[7:0]] <= mw_data; t1b[mw_idx[7:0]] <= mw_data;
                        end else begin
                            t2[mw_idx[7:0]] <= mw_data; t2b[mw_idx[7:0]] <= mw_data;
                        end
                D_BUFA: begin bufa[mw_idx[8:0]] <= mw_data; bufa2[mw_idx[8:0]] <= mw_data; end
                D_BUFB: begin bufb[mw_idx[8:0]] <= mw_data; bufb2[mw_idx[8:0]] <= mw_data; end
                D_CHA:  cha[{mw_bank, mw_idx[5:0]}] <= mw_data;
                default: chb[{mw_bank, mw_idx[5:0]}] <= mw_data;
            endcase
        end
    end

    // ---------------- chunk bookkeeping ----------------
    // N/4 words in chunks of CHW words; every chunk is full except the last.
    // rd_k / cp_k / wr_k count chunks fully read / computed / written.
    //   read  chunk rd_k when rd_k < cp_k + 2 (its bank's previous chunk is computed)
    //   compute chunk cp_k when cp_k < rd_k and cp_k < wr_k + 2 (output bank free)
    //   write chunk wr_k when wr_k < cp_k
    wire [21:0] n_words = c_n[23:2];
    reg  [16:0] nchunks;
    reg  [6:0]  last_cw;        // words in the last chunk (1..64)
    reg  [16:0] rd_k, cp_k, wr_k;
    wire [6:0]  rd_cw = (rd_k == nchunks - 17'd1) ? last_cw : 7'd64;
    // Streaming reads are decoupled: chunk ar_k's bursts are issued as soon as
    // its bank is free (ar_k < cp_k + 2), up to 8 bursts in flight; a burst
    // queue routes the in-order R beats, and the last burst of a chunk bumps
    // rd_k (chunk fully read).
    reg  [16:0] ar_k;
    wire [6:0]  ar_cw = (ar_k == nchunks - 17'd1) ? last_cw : 7'd64;
    wire [6:0]  cp_cw = (cp_k == nchunks - 17'd1) ? last_cw : 7'd64;
    wire [6:0]  wr_cw = (wr_k == nchunks - 17'd1) ? last_cw : 7'd64;

    // ---------------- control FSM (reader) ----------------
    localparam [3:0] S_IDLE = 4'd0, S_BUFA = 4'd2, S_BUFB = 4'd3, S_STREAM = 4'd4,
                     S_RB = 4'd5, S_RFIN = 4'd6, S_DONE = 4'd9, S_AR = 4'd10, S_R = 4'd11;
    reg [3:0]  st, st_ret;      // st_ret: where to go after a read job
    reg [31:0] rd_addr;
    reg [10:0] rd_rem;          // words left in the read job
    reg [31:0] pa, pb;          // FULL stream pointers
    reg [1:0]  ar_ph;           // streaming AR: 0 next chunk, 1 A bursts, 2 B bursts
    reg [31:0] ar_addr;
    reg [6:0]  ar_rem;          // words left in this operand of the chunk
    reg [5:0]  ar_idx;          // word index of the next burst in the chunk
    reg        q_dst [0:7];     // burst queue: 0 = CHA, 1 = CHB
    reg        q_bank[0:7];
    reg [5:0]  q_idx [0:7];
    reg        q_last[0:7];     // last burst of its chunk
    reg [2:0]  q_wp, q_rp;
    reg [3:0]  q_cnt;
    reg [5:0]  r_off;           // beat within the head burst
    wire       no_full = (c_ma != M_FULL) && (c_mb != M_FULL);
    wire [10:0] aw2k = (ar_addr[11:2] == 10'd0) ? 11'd1024 : {1'b0, (10'd0 - ar_addr[11:2])};
    wire [6:0]  abw  = (aw2k < {4'd0, ar_rem}) ? aw2k[6:0] : ar_rem;
    wire        s_push = (st == S_STREAM) && arvalid && arready;
    wire        s_beat = (st == S_STREAM) && rvalid && (q_cnt != 4'd0);
    wire        s_pop  = s_beat && rlast;

    wire [10:0] w2k  = (rd_addr[11:2] == 10'd0) ? 11'd1024 : {1'b0, (10'd0 - rd_addr[11:2])};
    wire [10:0] cap  = (w2k > 11'd64) ? 11'd64 : w2k;
    wire [10:0] bw   = (rd_rem < cap) ? rd_rem : cap;
    assign rready = (st == S_R) || ((st == S_STREAM) && (q_cnt != 4'd0));

    // words needed to cover len bytes starting at byte offset off
    function [10:0] nwords(input [1:0] off, input [11:0] len);
        nwords = ({9'd0, off} + {1'b0, len} + 11'd3) >> 2;
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; st_ret <= S_IDLE; done <= 1'b0;
            arvalid <= 1'b0; araddr <= 0; arlen <= 0;
            rd_addr <= 0; rd_rem <= 0; rd_dst <= 0; rd_idx <= 0; rd_bank <= 1'b0;
            mw_v <= 1'b0; mw_dst <= 0; mw_idx <= 0; mw_bank <= 1'b0; mw_data <= 0;
            pa <= 0; pb <= 0; nchunks <= 0; last_cw <= 7'd64; rd_k <= 0;
            ar_k <= 0; ar_ph <= 2'd0; ar_addr <= 0; ar_rem <= 0; ar_idx <= 0;
            q_wp <= 0; q_rp <= 0; q_cnt <= 0; r_off <= 0;
        end else begin
            done <= 1'b0; mw_v <= 1'b0;
            case (st)
                S_IDLE: if (start) begin
                    pa <= c_a; pb <= c_b;
                    nchunks <= n_words[21:6] + {16'd0, (n_words[5:0] != 6'd0)};
                    last_cw <= (n_words[5:0] == 6'd0) ? 7'd64 : {1'b0, n_words[5:0]};
                    rd_k <= 0; ar_k <= 0; ar_ph <= 2'd0;
                    q_wp <= 0; q_rp <= 0; q_cnt <= 0; r_off <= 0;
                    rd_addr <= c_tab; rd_rem <= 11'd512; rd_dst <= D_TAB; rd_idx <= 0;
                    st <= S_AR; st_ret <= S_BUFA;
                end
                S_BUFA: begin
                    if (c_ma != M_FULL) begin
                        rd_addr <= {c_a[31:2], 2'b00}; rd_rem <= nwords(c_a[1:0], c_lena);
                        rd_dst <= D_BUFA; rd_idx <= 0; st <= S_AR; st_ret <= S_BUFB;
                    end else st <= S_BUFB;
                end
                S_BUFB: begin
                    if (c_mb != M_FULL) begin
                        rd_addr <= {c_b[31:2], 2'b00}; rd_rem <= nwords(c_b[1:0], c_lenb);
                        rd_dst <= D_BUFB; rd_idx <= 0; st <= S_AR; st_ret <= S_STREAM;
                    end else st <= S_STREAM;
                end
                S_STREAM: begin
                    if (wr_k == nchunks) st <= S_DONE;
                    // ---- AR side ----
                    case (ar_ph)
                        2'd0: if (ar_k != nchunks && ar_k < cp_k + 17'd2 && q_cnt <= 4'd4) begin
                            if (no_full) begin
                                ar_k <= ar_k + 17'd1; rd_k <= rd_k + 17'd1;
                            end else if (c_ma == M_FULL) begin
                                ar_addr <= pa; ar_rem <= ar_cw; ar_idx <= 0;
                                pa <= pa + {23'd0, ar_cw, 2'b00};
                                ar_ph <= 2'd1;
                            end else begin
                                ar_addr <= pb; ar_rem <= ar_cw; ar_idx <= 0;
                                pb <= pb + {23'd0, ar_cw, 2'b00};
                                ar_ph <= 2'd2;
                            end
                        end
                        default: begin
                            if (!arvalid) begin
                                arvalid <= 1'b1; araddr <= ar_addr; arlen <= {1'b0, abw} - 8'd1;
                            end else if (arready) begin
                                arvalid <= 1'b0;
                                q_dst[q_wp]  <= (ar_ph == 2'd2);
                                q_bank[q_wp] <= ar_k[0];
                                q_idx[q_wp]  <= ar_idx;
                                q_last[q_wp] <= (ar_rem == abw) && ((ar_ph == 2'd2) || (c_mb != M_FULL));
                                q_wp <= q_wp + 3'd1;
                                ar_addr <= ar_addr + {23'd0, abw, 2'b00};
                                ar_rem  <= ar_rem - abw;
                                ar_idx  <= ar_idx + abw[5:0];
                                if (ar_rem == abw) begin
                                    if (ar_ph == 2'd1 && c_mb == M_FULL) begin
                                        ar_addr <= pb; ar_rem <= ar_cw; ar_idx <= 0;
                                        pb <= pb + {23'd0, ar_cw, 2'b00};
                                        ar_ph <= 2'd2;
                                    end else begin
                                        ar_k <= ar_k + 17'd1; ar_ph <= 2'd0;
                                    end
                                end
                            end
                        end
                    endcase
                    // ---- R side: in-order beats of the queued bursts ----
                    if (s_beat) begin
                        mw_v <= 1'b1;
                        mw_dst <= q_dst[q_rp] ? D_CHB : D_CHA;
                        mw_bank <= q_bank[q_rp];
                        mw_idx <= {4'd0, q_idx[q_rp] + r_off};
                        mw_data <= rdata;
                        r_off <= rlast ? 6'd0 : r_off + 6'd1;
                        if (rlast) begin
                            q_rp <= q_rp + 3'd1;
                            if (q_last[q_rp]) rd_k <= rd_k + 17'd1;
                        end
                    end
                    q_cnt <= q_cnt + {3'd0, s_push} - {3'd0, s_pop};
                end
                S_RB: st <= S_STREAM;   // unused
                S_RFIN: st <= S_STREAM; // unused
                S_DONE: begin done <= 1'b1; st <= S_IDLE; end
                // ---- generic read job: rd_rem words from rd_addr -> rd_dst ----
                S_AR: begin
                    if (rd_rem == 0) begin
                        st <= st_ret;
                    end else if (!arvalid) begin
                        arvalid <= 1'b1; araddr <= rd_addr; arlen <= bw[7:0] - 8'd1;
                    end else if (arready) begin
                        arvalid <= 1'b0;
                        rd_addr <= rd_addr + {19'd0, bw, 2'b00};
                        rd_rem  <= rd_rem - bw;
                        st <= S_R;
                    end
                end
                S_R: if (rvalid) begin
                    mw_v <= 1'b1; mw_dst <= rd_dst; mw_idx <= rd_idx; mw_bank <= rd_bank;
                    mw_data <= rdata;
                    rd_idx <= rd_idx + 1'b1;
                    if (rlast) st <= S_AR;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    // ---------------- compute pipeline ----------------
    // One chunk at a time: the next chunk starts once every output byte of
    // the current one is in its cho bank.
    // 2-lane mode (COLS >= 2): elements e, e+1 (e even) are issued together;
    // they share the chunk word; lane 1's column / row is the next element's
    // (wrapping to the next row at the end of a row).
    reg        c_l2;
    reg        cp_busy;
    reg        cp_bank;         // bank of the chunk being computed
    reg        comp_go;         // first cycle of a chunk
    reg [8:0]  cp_e;            // element index in chunk
    reg [8:0]  cp_ne;           // elements in chunk
    reg [15:0] col;             // persists across chunks
    reg [23:0] row;
    reg [8:0]  out_cnt;         // elements written to cho

    wire [11:0] ia = (c_ma == M_COL) ? {c_a[1:0]} + col[11:0] :
                     (c_ma == M_ROW) ? {c_a[1:0]} + row[11:0] : {10'd0, c_a[1:0]};
    wire [11:0] ib = (c_mb == M_COL) ? {c_b[1:0]} + col[11:0] :
                     (c_mb == M_ROW) ? {c_b[1:0]} + row[11:0] : {10'd0, c_b[1:0]};
    // lane 1 = element e+1: next column, wrapping to column 0 of the next row
    wire        wrap1 = (col == c_cols - 16'd1);
    wire [11:0] col1  = wrap1 ? 12'd0 : col[11:0] + 12'd1;
    wire [11:0] row1  = wrap1 ? row[11:0] + 12'd1 : row[11:0];
    wire [11:0] ia_1 = (c_ma == M_COL) ? {10'd0, c_a[1:0]} + col1 :
                       (c_ma == M_ROW) ? {10'd0, c_a[1:0]} + row1 : {10'd0, c_a[1:0]};
    wire [11:0] ib_1 = (c_mb == M_COL) ? {10'd0, c_b[1:0]} + col1 :
                       (c_mb == M_ROW) ? {10'd0, c_b[1:0]} + row1 : {10'd0, c_b[1:0]};
    wire [16:0] col2  = {1'b0, col} + 17'd2;   // 2-lane column advance

    // stage 0 -> 1: addresses
    reg        v1; reg [5:0] w1; reg [1:0] e1; reg [8:0] ba1, bb1; reg [1:0] sa1, sb1;
    // stage 1 -> 2: memory data
    reg        v2; reg [31:0] wa2, wb2; reg [1:0] sa2, sb2;  // wa2/wb2: stage-2 temporaries
    // stage 2 -> 3: table addresses
    reg        v3; reg [7:0] ta3, tb3;
    // stage 3 -> 4: table data
    reg        v4; reg signed [31:0] x4, y4;
    // stage 4 -> 5: add/sub, multiplier operands
    reg        v5; reg signed [31:0] s5, mx5, my5;
    // stages 5..7: product
    reg        v6, v7; reg signed [31:0] s6, s7, p6, p7;
    // requant: q1 shift, q2/q3 product, q4 srdhm, q5 rdbpot, q6 clamp
    reg        v8, q2v, q3v, q4v, q5v, q6v;
    reg signed [31:0] raw8, q1x;
    reg signed [63:0] q2p, q3p;
    reg signed [31:0] q4s, q5r;
    reg        [7:0]  q6b;
    reg        q1v;
    // lane 1 (same stages)
    reg [8:0]  ba1_1, bb1_1; reg [1:0] sa1_1, sb1_1, sa2_1, sb2_1;
    reg [31:0] wa2_1, wb2_1, bufa_q1, bufb_q1;
    reg [7:0]  ta3_1, tb3_1;
    reg signed [31:0] x4_1, y4_1, s5_1, mx5_1, my5_1, s6_1, s7_1, p6_1, p7_1;
    reg signed [31:0] raw8_1, q1x_1, q4s_1, q5r_1;
    reg signed [63:0] q2p_1, q3p_1;
    reg        [7:0]  q6b_1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cp_busy <= 1'b0; cp_bank <= 1'b0; comp_go <= 1'b0; cp_k <= 0; c_l2 <= 1'b0;
            cp_e <= 0; cp_ne <= 0; col <= 0; row <= 0;
            v1 <= 0; v2 <= 0; v3 <= 0; v4 <= 0; v5 <= 0; v6 <= 0; v7 <= 0; v8 <= 0;
            q1v <= 0; q2v <= 0; q3v <= 0; q4v <= 0; q5v <= 0; q6v <= 0;
        end else begin
            comp_go <= 1'b0;
            v1 <= 1'b0;
            if (st == S_IDLE && start) begin
                col <= 0; row <= 0; cp_k <= 0; cp_busy <= 1'b0;
                c_l2 <= (c_cols >= 16'd2);
            end else if (!cp_busy) begin
                if (cp_k < rd_k && cp_k < wr_k + 17'd2) begin
                    cp_busy <= 1'b1; cp_bank <= cp_k[0]; comp_go <= 1'b1;
                    cp_e <= 0; cp_ne <= {cp_cw, 2'b00};
                end
            end else if (!comp_go && cp_e != cp_ne) begin
                // ---- stage 0: issue (1 or 2 elements) ----
                v1   <= 1'b1;
                if (c_l2) begin
                    cp_e <= cp_e + 9'd2;
                    if (col2 >= {1'b0, c_cols}) begin
                        col <= col2[15:0] - c_cols; row <= row + 1'b1;
                    end else col <= col2[15:0];
                end else begin
                    cp_e <= cp_e + 1'b1;
                    if (col == c_cols - 16'd1) begin col <= 0; row <= row + 1'b1; end
                    else col <= col + 1'b1;
                end
            end else if (!comp_go && out_cnt == cp_ne) begin
                cp_busy <= 1'b0; cp_k <= cp_k + 17'd1;
            end
            v2 <= v1; v3 <= v2; v4 <= v3; v5 <= v4; v6 <= v5; v7 <= v6; v8 <= v7;
            q1v <= v8; q2v <= q1v; q3v <= q2v; q4v <= q3v; q5v <= q4v; q6v <= q5v;
        end
    end

    // datapath registers (no reset: lets the memories map to block RAM)
    reg [31:0] cha_q, chb_q, bufa_q, bufb_q;
    always @(posedge clk) begin
        // stage 0 -> 1: operand word addresses
        w1  <= cp_e[7:2];
        e1  <= cp_e[1:0];
        ba1 <= ia[10:2]; sa1 <= ia[1:0];
        bb1 <= ib[10:2]; sb1 <= ib[1:0];
        // stage 1: read operand words
        cha_q  <= cha[{cp_bank, w1}];
        chb_q  <= chb[{cp_bank, w1}];
        bufa_q <= bufa[ba1];
        bufb_q <= bufb[bb1];
        sa2 <= (c_ma == M_FULL) ? e1 : sa1;
        sb2 <= (c_mb == M_FULL) ? e1 : sb1;
        // stage 2: byte select -> table index (value + 128)
        wa2 = (c_ma == M_FULL) ? cha_q : bufa_q;
        wb2 = (c_mb == M_FULL) ? chb_q : bufb_q;
        ta3 <= wa2[8*sa2 +: 8] ^ 8'h80;
        tb3 <= wb2[8*sb2 +: 8] ^ 8'h80;
        // stage 3: table read
        x4 <= t1[ta3];
        y4 <= t2[tb3];
        // stage 4: add / sub, multiplier operands
        s5  <= (c_op == 2'd0) ? (x4 + y4) : (x4 - y4);
        mx5 <= (c_op == 2'd2) ? x4 : (x4 - y4);
        my5 <= (c_op == 2'd2) ? y4 : (x4 - y4);
        // stages 5..7: low 32 bits of the product
        s6 <= s5; p6 <= mx5 * my5;
        s7 <= s6; p7 <= p6;
        raw8 <= c_op[1] ? p7 : s7;
        // requant (same as the GEMM q1..q6)
        q1x <= raw8 <<< c_ls;
        q2p <= q1x * c_mult;
        q3p <= q2p;
        begin : ew_srdhm
            reg signed [63:0] s;
            s = q3p + (q3p[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824);
            s = s + (s[63] ? 64'sd2147483647 : 64'sd0);
            q4s <= s[62:31];
        end
        begin : ew_rdbpot
            reg signed [31:0] mask, rem, thr;
            mask = (32'sd1 <<< c_rs) - 32'sd1;
            rem  = q4s & mask;
            thr  = (mask >>> 1) + (q4s[31] ? 32'sd1 : 32'sd0);
            q5r <= (q4s >>> c_rs) + ((rem > thr) ? 32'sd1 : 32'sd0);
        end
        begin : ew_clamp
            reg signed [31:0] v;
            v = q5r + c_ooff;
            if (v < c_amin) v = c_amin;
            if (v > c_amax) v = c_amax;
            q6b <= v[7:0];
        end
    end

    // lane 1 datapath (2-lane mode only; ignored otherwise)
    always @(posedge clk) begin
        ba1_1 <= ia_1[10:2]; sa1_1 <= ia_1[1:0];
        bb1_1 <= ib_1[10:2]; sb1_1 <= ib_1[1:0];
        bufa_q1 <= bufa2[ba1_1];
        bufb_q1 <= bufb2[bb1_1];
        sa2_1 <= (c_ma == M_FULL) ? {e1[1], 1'b1} : sa1_1;
        sb2_1 <= (c_mb == M_FULL) ? {e1[1], 1'b1} : sb1_1;
        wa2_1 = (c_ma == M_FULL) ? cha_q : bufa_q1;
        wb2_1 = (c_mb == M_FULL) ? chb_q : bufb_q1;
        ta3_1 <= wa2_1[8*sa2_1 +: 8] ^ 8'h80;
        tb3_1 <= wb2_1[8*sb2_1 +: 8] ^ 8'h80;
        x4_1 <= t1b[ta3_1];
        y4_1 <= t2b[tb3_1];
        s5_1  <= (c_op == 2'd0) ? (x4_1 + y4_1) : (x4_1 - y4_1);
        mx5_1 <= (c_op == 2'd2) ? x4_1 : (x4_1 - y4_1);
        my5_1 <= (c_op == 2'd2) ? y4_1 : (x4_1 - y4_1);
        s6_1 <= s5_1; p6_1 <= mx5_1 * my5_1;
        s7_1 <= s6_1; p7_1 <= p6_1;
        raw8_1 <= c_op[1] ? p7_1 : s7_1;
        q1x_1 <= raw8_1 <<< c_ls;
        q2p_1 <= q1x_1 * c_mult;
        q3p_1 <= q2p_1;
        begin : ew_srdhm_1
            reg signed [63:0] s;
            s = q3p_1 + (q3p_1[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824);
            s = s + (s[63] ? 64'sd2147483647 : 64'sd0);
            q4s_1 <= s[62:31];
        end
        begin : ew_rdbpot_1
            reg signed [31:0] mask, rem, thr;
            mask = (32'sd1 <<< c_rs) - 32'sd1;
            rem  = q4s_1 & mask;
            thr  = (mask >>> 1) + (q4s_1[31] ? 32'sd1 : 32'sd0);
            q5r_1 <= (q4s_1 >>> c_rs) + ((rem > thr) ? 32'sd1 : 32'sd0);
        end
        begin : ew_clamp_1
            reg signed [31:0] v;
            v = q5r_1 + c_ooff;
            if (v < c_amin) v = c_amin;
            if (v > c_amax) v = c_amax;
            q6b_1 <= v[7:0];
        end
    end

    // pack output bytes into cho words
    reg [23:0] pk;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_cnt <= 0; pk <= 0;
        end else begin
            if (comp_go) out_cnt <= 0;
            else if (q6v && c_l2) begin
                if (!out_cnt[1]) pk[15:0] <= {q6b_1, q6b};
                out_cnt <= out_cnt + 9'd2;
            end else if (q6v) begin
                case (out_cnt[1:0])
                    2'd0: pk[7:0]   <= q6b;
                    2'd1: pk[15:8]  <= q6b;
                    2'd2: pk[23:16] <= q6b;
                    default: ;
                endcase
                out_cnt <= out_cnt + 1'b1;
            end
        end
    end
    always @(posedge clk) begin
        if (q6v && (c_l2 ? out_cnt[1] : (out_cnt[1:0] == 2'd3)))
            cho[{cp_bank, out_cnt[7:2]}] <= c_l2 ? {q6b_1, q6b, pk[15:0]} : {q6b, pk};
    end

    // ---------------- writer ----------------
    // Drains computed chunks in order; w_addr runs on across chunks.
    localparam [1:0] W_IDLE = 2'd0, W_AW = 2'd1, W_W = 2'd2, W_B = 2'd3;
    reg [1:0]  ws;
    reg [31:0] w_addr;
    reg [6:0]  w_rem;           // words left in the chunk
    reg [6:0]  w_idx;           // cho word index
    reg        w_bank;
    reg [6:0]  w_blen;          // beats in this burst
    reg [6:0]  w_beat;
    assign wdata = cho[{w_bank, w_idx[5:0]}];
    wire [10:0] ww2k = (w_addr[11:2] == 10'd0) ? 11'd1024 : {1'b0, (10'd0 - w_addr[11:2])};
    wire [6:0]  wbw  = ({4'd0, w_rem} < ww2k) ? w_rem : ww2k[6:0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ws <= W_IDLE; w_addr <= 0; w_rem <= 0; w_idx <= 0; w_bank <= 1'b0;
            w_blen <= 0; w_beat <= 0; wr_k <= 0;
            awvalid <= 0; awaddr <= 0; awlen <= 0; wvalid <= 0; wlast <= 0;
        end else begin
            case (ws)
                W_IDLE: begin
                    if (st == S_IDLE && start) begin
                        wr_k <= 0; w_addr <= c_c;
                    end else if (wr_k < cp_k) begin
                        w_rem <= wr_cw; w_idx <= 0; w_bank <= wr_k[0]; ws <= W_AW;
                    end
                end
                W_AW: begin
                    if (w_rem == 0) begin
                        wr_k <= wr_k + 17'd1; ws <= W_IDLE;
                    end else if (!awvalid) begin
                        awvalid <= 1'b1; awaddr <= w_addr; awlen <= {1'b0, wbw} - 8'd1;
                        w_blen <= wbw;
                    end else if (awready) begin
                        awvalid <= 1'b0;
                        wvalid <= 1'b1; wlast <= (w_blen == 7'd1); w_beat <= 7'd1;
                        ws <= W_W;
                    end
                end
                W_W: if (wready) begin
                    w_idx <= w_idx + 1'b1;
                    if (wlast) begin
                        wvalid <= 1'b0; wlast <= 1'b0; ws <= W_B;
                    end else begin
                        wlast <= (w_beat == w_blen - 7'd1);
                        w_beat <= w_beat + 1'b1;
                    end
                end
                W_B: if (bvalid) begin
                    w_addr <= w_addr + {23'd0, w_blen, 2'b00};
                    w_rem  <= w_rem - w_blen;
                    ws <= W_AW;
                end
                default: ws <= W_IDLE;
            endcase
        end
    end
endmodule

//////////////////////////////////////////////////////////////////////////////
// NPU_SM: int8 SOFTMAX row engine (CUSTOM-0 funct3 = 5)
//
// Per row of D int8 values x[0..D-1] (TFLM reference_ops::Softmax, int8 out):
//   STATS : mx  = max x ;  sum = SUM_c acc[mx - x[c]]       -> rd = sum
//   (CPU) : sc, nbits = GetReciprocal(sum, 12) ; shift = nbits + 23
//   OUT   : y[c] = clamp(RDBPOT(SRDHM(exp[mx - x[c]], sc), shift) - 128)
// acc[] / exp[] are the 256-entry int32 tables software builds from the
// op's params (FixedPointAccum / FixedPoint0 raws of exp(-d * beta * scale),
// zero below diff_min), so every arithmetic step is TFLM's own; only the
// reciprocal stays on the CPU. Operands are >= 0 here (exp >= 0, sc >= 0),
// which is the CPU-checked fast-path condition, so SRDHM / RDBPOT reduce to
// the unsigned forms below.
//
// funct7 0: rs1 = table base (512 words: acc[0..255], exp[0..255]) -> load
//        1: rs1 = row address (any byte alignment), rs2 = D (1..1020) -> STATS
//        2: rs1 = shift (0..31)
//        3: rs1 = output address (any byte alignment), rs2 = sc (0..2^31-1)
//           -> OUT, written with WSTRB byte masks (neighbour bytes untouched)
// Each instruction completes when its work (including the B response of
// the output write) is done. Cache coherence is handled in software.
//////////////////////////////////////////////////////////////////////////////
module NPU_SM (
    input clk,
    input rst_n,
    input             cmd,
    input      [2:0]  sel,
    input      [31:0] rs1,
    input      [31:0] rs2,
    output reg        done,
    output reg [31:0] result,
    // AXI4 master (shared by the NPU top)
    output reg [31:0] araddr,
    output reg [7:0]  arlen,
    output reg        arvalid,
    input             arready,
    input      [31:0] rdata,
    input             rvalid,
    input             rlast,
    output            rready,
    output reg [31:0] awaddr,
    output reg [7:0]  awlen,
    output reg        awvalid,
    input             awready,
    output     [31:0] wdata,
    output     [3:0]  wstrb,
    output reg        wlast,
    output reg        wvalid,
    input             wready,
    input             bvalid
);
    // ---------------- configuration / row state ----------------
    reg [1:0]  c_off;           // row start byte offset
    reg [9:0]  c_d;             // row length (1..1020)
    reg [4:0]  c_shift;
    reg [30:0] c_sc;
    reg [31:0] c_out;
    reg signed [7:0] rmax;
    reg [31:0] sum;

    // ---------------- memories ----------------
    (* ram_style = "block" *) reg [31:0] tab [0:511];     // acc | exp
    (* ram_style = "block" *) reg [31:0] rowbuf [0:255];
    (* ram_style = "distributed" *) reg [31:0] obuf [0:255];

    // registered reader write (also feeds the running max)
    localparam D_TAB = 1'b0, D_ROW = 1'b1;
    reg        rd_dst;
    reg [8:0]  rd_idx;
    reg        mw_v, mw_dst;
    reg [8:0]  mw_idx;
    reg [31:0] mw_data;
    always @(posedge clk) begin
        if (mw_v) begin
            if (mw_dst == D_TAB) tab[mw_idx] <= mw_data;
            else                 rowbuf[mw_idx[7:0]] <= mw_data;
        end
    end

    // ---------------- control FSM ----------------
    localparam [3:0] S_IDLE = 4'd0, S_AR = 4'd1, S_R = 4'd2, S_SUMGO = 4'd3, S_SUM = 4'd4,
                     S_OUT = 4'd5, S_WRGO = 4'd6, S_WR = 4'd7, S_DONE = 4'd8;
    reg [3:0]  st, st_ret;
    reg [31:0] rd_addr;
    reg [9:0]  rd_rem;
    reg        is_out;          // pass type: 0 = sum, 1 = out
    reg [9:0]  iss;             // elements issued in this pass
    reg        pass_go;         // pulse: start a pass
    wire       pipe_busy;
    reg        wr_go;
    wire       wr_done;

    wire [10:0] w2k = (rd_addr[11:2] == 10'd0) ? 11'd1024 : {1'b0, (10'd0 - rd_addr[11:2])};
    wire [10:0] cap = (w2k > 11'd64) ? 11'd64 : w2k;
    wire [10:0] bw  = ({1'b0, rd_rem} < cap) ? {1'b0, rd_rem} : cap;
    assign rready = (st == S_R);

    function [9:0] nwords(input [1:0] off, input [9:0] len);   // <= 256
        reg [10:0] t;
        begin
            t = {9'd0, off} + {1'b0, len} + 11'd3;
            nwords = {1'b0, t[10:2]};
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; st_ret <= S_IDLE; done <= 1'b0; result <= 0;
            arvalid <= 1'b0; araddr <= 0; arlen <= 0;
            rd_addr <= 0; rd_rem <= 0; rd_dst <= D_TAB; rd_idx <= 0;
            mw_v <= 1'b0; mw_dst <= D_TAB; mw_idx <= 0; mw_data <= 0;
            c_off <= 0; c_d <= 10'd1; c_shift <= 0; c_sc <= 0; c_out <= 0;
            is_out <= 1'b0; pass_go <= 1'b0; wr_go <= 1'b0;
        end else begin
            done <= 1'b0; mw_v <= 1'b0; pass_go <= 1'b0; wr_go <= 1'b0;
            case (st)
                S_IDLE: if (cmd) begin
                    case (sel)
                        3'd0: begin
                            rd_addr <= {rs1[31:2], 2'b00}; rd_rem <= 10'd512;
                            rd_dst <= D_TAB; rd_idx <= 0; st <= S_AR; st_ret <= S_DONE;
                        end
                        3'd1: begin
                            c_off <= rs1[1:0]; c_d <= rs2[9:0];
                            rd_addr <= {rs1[31:2], 2'b00}; rd_rem <= nwords(rs1[1:0], rs2[9:0]);
                            rd_dst <= D_ROW; rd_idx <= 0; st <= S_AR; st_ret <= S_SUMGO;
                        end
                        3'd2: begin c_shift <= rs1[4:0]; st <= S_DONE; end
                        3'd3: begin
                            c_out <= rs1; c_sc <= rs2[30:0];
                            is_out <= 1'b1; pass_go <= 1'b1; st <= S_OUT;
                        end
                        default: st <= S_DONE;
                    endcase
                end
                S_SUMGO: begin is_out <= 1'b0; pass_go <= 1'b1; st <= S_SUM; end
                S_SUM: if (!pass_go && iss == c_d && !pipe_busy) begin
                    result <= sum; st <= S_DONE;
                end
                S_OUT: if (!pass_go && iss == c_d && !pipe_busy) st <= S_WRGO;
                S_WRGO: begin wr_go <= 1'b1; st <= S_WR; end
                S_WR: if (wr_done) st <= S_DONE;
                S_DONE: begin done <= 1'b1; st <= S_IDLE; end
                // ---- read job: rd_rem words from rd_addr -> rd_dst ----
                S_AR: begin
                    if (rd_rem == 0) begin
                        st <= st_ret;
                    end else if (!arvalid) begin
                        arvalid <= 1'b1; araddr <= rd_addr; arlen <= bw[7:0] - 8'd1;
                    end else if (arready) begin
                        arvalid <= 1'b0;
                        rd_addr <= rd_addr + {19'd0, bw, 2'b00};
                        rd_rem  <= rd_rem - bw[9:0];
                        st <= S_R;
                    end
                end
                S_R: if (rvalid) begin
                    mw_v <= 1'b1; mw_dst <= rd_dst; mw_idx <= rd_idx; mw_data <= rdata;
                    rd_idx <= rd_idx + 1'b1;
                    if (rlast) st <= S_AR;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    // ---------------- running max over the row bytes as they arrive ----------------
    // byte position p = 4 * word + lane is part of the row when c_off <= p < c_off + D
    // Two stages (timing): mask the bytes outside the row to -128, then a
    // 2-level max tree merged into rmax. The last word lands in rmax 2 cycles
    // after its R beat; the element pipeline reads rmax at the earliest 5
    // cycles after it (S_AR -> S_SUMGO -> S_SUM -> stages 1..3).
    wire [10:0] p_end = {9'd0, c_off} + {1'b0, c_d};
    reg        mx_v;
    reg [31:0] mx_b;
    integer li;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mx_v <= 1'b0; mx_b <= 32'h80808080;
        end else begin
            mx_v <= mw_v && mw_dst == D_ROW;
            for (li = 0; li < 4; li = li + 1)
                mx_b[8*li +: 8] <= (({1'b0, mw_idx[7:0], 2'b00} + li) >= {9'd0, c_off} &&
                                    ({1'b0, mw_idx[7:0], 2'b00} + li) < p_end)
                                   ? mw_data[8*li +: 8] : 8'h80;
        end
    end
    wire signed [7:0] mx0 = mx_b[7:0],   mx1 = mx_b[15:8];
    wire signed [7:0] mx2 = mx_b[23:16], mx3 = mx_b[31:24];
    wire signed [7:0] mx01 = (mx0 > mx1) ? mx0 : mx1;
    wire signed [7:0] mx23 = (mx2 > mx3) ? mx2 : mx3;
    wire signed [7:0] mxw  = (mx01 > mx23) ? mx01 : mx23;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rmax <= -8'sd128;
        else if (st == S_IDLE && cmd && sel == 3'd1) rmax <= -8'sd128;
        else if (mx_v && mxw > rmax) rmax <= mxw;
    end

    // ---------------- element pipeline ----------------
    // 1: rowbuf address  2: rowbuf word  3: table index d = max - x
    // 4: table word      sum: 5 accumulate
    // out: 5 operand  6,7 product  8 srdhm  9 rdbpot  10 clamp  -> packer
    reg v1, v2, v3, v4, v5, v6, v7, v8, v9, v10;
    assign pipe_busy = v1 | v2 | v3 | v4 | v5 | v6 | v7 | v8 | v9 | v10;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            iss <= 0; sum <= 0;
            v1 <= 0; v2 <= 0; v3 <= 0; v4 <= 0; v5 <= 0; v6 <= 0; v7 <= 0; v8 <= 0; v9 <= 0; v10 <= 0;
        end else begin
            v1 <= 1'b0;
            if (pass_go) begin
                iss <= 0;
                if (!is_out) sum <= 0;
            end else if ((st == S_SUM || st == S_OUT) && iss != c_d) begin
                v1 <= 1'b1; iss <= iss + 1'b1;
            end
            v2 <= v1; v3 <= v2; v4 <= v3;
            v5 <= v4 & is_out; v6 <= v5; v7 <= v6; v8 <= v7; v9 <= v8; v10 <= v9;
            if (v4 && !is_out) sum <= sum + t4;
        end
    end

    reg [7:0]  ra1;  reg [1:0] ln1, ln2;
    reg [31:0] rw2;
    reg [7:0]  d3;
    reg [31:0] t4;
    reg [30:0] m5;
    reg [61:0] p6, p7;
    reg [30:0] h8;
    reg [31:0] u9;
    reg [7:0]  y10;
    wire [9:0] pos0 = {8'd0, c_off} + iss;
    always @(posedge clk) begin
        ra1 <= pos0[9:2]; ln1 <= pos0[1:0];
        rw2 <= rowbuf[ra1]; ln2 <= ln1;
        d3  <= rmax - $signed(rw2[8*ln2 +: 8]);
        t4  <= tab[{is_out, d3}];
        m5  <= t4[30:0];
        p6  <= m5 * c_sc;
        p7  <= p6;
        begin : sm_srdhm
            reg [62:0] s;
            s = {1'b0, p7} + 63'h40000000;
            h8 <= s[61:31];
        end
        begin : sm_rdbpot
            reg [30:0] mask;
            mask = (31'd1 << c_shift) - 31'd1;
            u9 <= {1'b0, h8 >> c_shift} + (((h8 & mask) > (mask >> 1)) ? 32'd1 : 32'd0);
        end
        y10 <= (u9 > 32'd255) ? 8'h7F : (u9[7:0] ^ 8'h80);
    end

    // ---------------- packer: output bytes -> obuf words ----------------
    reg [9:0]  jp;              // output byte position (c_out[1:0] + index)
    reg [31:0] pk;
    wire [9:0] j_last = {8'd0, c_out[1:0]} + c_d - 10'd1;
    reg [31:0] pk_n;
    always @(*) begin
        pk_n = pk;
        pk_n[8*jp[1:0] +: 8] = y10;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin jp <= 0; pk <= 0; end
        else if (pass_go) jp <= {8'd0, c_out[1:0]};
        else if (v10) begin pk <= pk_n; jp <= jp + 1'b1; end
    end
    always @(posedge clk) begin
        if (v10 && (jp[1:0] == 2'd3 || jp == j_last)) obuf[jp[9:2]] <= pk_n;
    end

    // ---------------- writer (byte strobes on the first / last word) ----------------
    localparam [1:0] W_IDLE = 2'd0, W_AW = 2'd1, W_W = 2'd2, W_B = 2'd3;
    reg [1:0]  ws;
    reg [31:0] w_addr;
    reg [8:0]  w_rem, w_idx, w_blen, w_beat;
    reg        w_fin;
    assign wr_done = w_fin;
    wire [9:0] w_tot = nwords(c_out[1:0], c_d);
    wire [1:0] e_ln  = c_out[1:0] + c_d[1:0];
    wire [3:0] s_first = 4'b1111 << c_out[1:0];
    wire [3:0] s_last  = (e_ln == 2'd0) ? 4'b1111 : ((4'b0001 << e_ln) - 4'b0001);
    assign wdata = obuf[w_idx[7:0]];
    assign wstrb = ((w_idx == 9'd0) ? s_first : 4'b1111) &
                   (({1'b0, w_idx} == w_tot - 10'd1) ? s_last : 4'b1111);
    wire [10:0] ww2k = (w_addr[11:2] == 10'd0) ? 11'd1024 : {1'b0, (10'd0 - w_addr[11:2])};
    wire [10:0] wcap = (ww2k > 11'd64) ? 11'd64 : ww2k;
    wire [8:0]  wbw  = ({2'd0, w_rem} < wcap) ? w_rem : wcap[8:0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ws <= W_IDLE; w_addr <= 0; w_rem <= 0; w_idx <= 0; w_blen <= 0; w_beat <= 0; w_fin <= 0;
            awvalid <= 0; awaddr <= 0; awlen <= 0; wvalid <= 0; wlast <= 0;
        end else begin
            w_fin <= 1'b0;
            case (ws)
                W_IDLE: if (wr_go) begin
                    w_addr <= {c_out[31:2], 2'b00}; w_rem <= w_tot[8:0]; w_idx <= 0; ws <= W_AW;
                end
                W_AW: begin
                    if (w_rem == 0) begin
                        w_fin <= 1'b1; ws <= W_IDLE;
                    end else if (!awvalid) begin
                        awvalid <= 1'b1; awaddr <= w_addr; awlen <= wbw[7:0] - 8'd1;
                        w_blen <= wbw;
                    end else if (awready) begin
                        awvalid <= 1'b0;
                        wvalid <= 1'b1; wlast <= (w_blen == 9'd1); w_beat <= 9'd1;
                        ws <= W_W;
                    end
                end
                W_W: if (wready) begin
                    w_idx <= w_idx + 1'b1;
                    if (wlast) begin
                        wvalid <= 1'b0; wlast <= 1'b0; ws <= W_B;
                    end else begin
                        wlast <= (w_beat == w_blen - 9'd1);
                        w_beat <= w_beat + 1'b1;
                    end
                end
                W_B: if (bvalid) begin
                    w_addr <= w_addr + {21'd0, w_blen, 2'b00};
                    w_rem  <= w_rem - w_blen;
                    ws <= W_AW;
                end
                default: ws <= W_IDLE;
            endcase
        end
    end
endmodule

//////////////////////////////////////////////////////////////////////////////
// NPU_CP: strided copy engine (CUSTOM-0 funct3 = 6) for TRANSPOSE / RESHAPE
//
// Streams T bytes in order from a read pattern to a write pattern:
//   read : rows_r rows of len_r bytes, row i at src + i * pitch_r
//   write: rows_w rows of len_w bytes, row j at dst + j * pitch_w
//   T = len_r * rows_r = len_w * rows_w
// e.g. one attention head of [125,8,64] -> [8,125,64]: read 125 rows of 64
// bytes at pitch 512, write 1 row of 8000 bytes.
// Each row is split into INCR bursts of <= 64 beats that never cross 4 KiB.
// Words go through a 256-word FIFO; a read burst is issued only when the
// FIFO has room for all of it (RREADY stays high), a write burst only when
// all of its data is in the FIFO. Writes are posted (as in the GEMM writer):
// RUN completes when every B response has arrived.
//
// Software contract (Platform/sw/project/npu_cp.h):
//   funct7 0: rs1 = src, rs2 = dst
//          1: rs1 = len_r (bytes), rs2 = rows_r
//          2: rs1 = len_w (bytes), rs2 = rows_w
//          3: rs1 = pitch_r, rs2 = pitch_w
//          7: RUN (instruction completes when the copy is in DDR)
// Rules: src, dst, lengths and pitches multiples of 4; 4 <= len < 2^24;
// 1 <= rows < 2^16; len_r * rows_r == len_w * rows_w; source and destination
// do not overlap. Cache coherence is handled in software.
//////////////////////////////////////////////////////////////////////////////
module NPU_CP (
    input clk,
    input rst_n,
    input             cfg_we,
    input      [2:0]  cfg_sel,
    input      [31:0] cfg_rs1,
    input      [31:0] cfg_rs2,
    input             start,
    output reg        done,
    output reg [31:0] araddr,
    output reg [7:0]  arlen,
    output reg        arvalid,
    input             arready,
    input      [31:0] rdata,
    input             rvalid,
    output            rready,
    output reg [31:0] awaddr,
    output reg [7:0]  awlen,
    output reg        awvalid,
    input             awready,
    output     [31:0] wdata,
    output reg        wlast,
    output reg        wvalid,
    input             wready,
    input             bvalid
);
    localparam DEPTH = 256;       // FIFO words
    localparam B_MAX = 8;         // outstanding write bursts

    // ---------------- configuration ----------------
    reg [31:0] c_src, c_dst, c_rp, c_wp;
    reg [21:0] c_rlen, c_wlen;    // row lengths in words
    reg [15:0] c_rrows, c_wrows;
    // RUN_SUM (cfg_sel 6 at start): every read row becomes ONE int32 word, the
    // sum of its signed bytes; the writer stores those words (MEAN's row sums).
    // RUN (cfg_sel 7) is the plain copy.
    reg        c_sum;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) c_sum <= 1'b0;
        else if (start) c_sum <= (cfg_sel == 3'd6);
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_src <= 0; c_dst <= 0; c_rp <= 0; c_wp <= 0;
            c_rlen <= 0; c_wlen <= 0; c_rrows <= 0; c_wrows <= 0;
        end else if (cfg_we) begin
            case (cfg_sel)
                3'd0: begin c_src <= cfg_rs1; c_dst <= cfg_rs2; end
                3'd1: begin c_rlen <= cfg_rs1[23:2]; c_rrows <= cfg_rs2[15:0]; end
                3'd2: begin c_wlen <= cfg_rs1[23:2]; c_wrows <= cfg_rs2[15:0]; end
                3'd3: begin c_rp <= cfg_rs1; c_wp <= cfg_rs2; end
                default: ;
            endcase
        end
    end

    // ---------------- FIFO ----------------
    reg        running;
    reg [31:0] fifo [0:DEPTH-1];  // distributed RAM, asynchronous read
    reg [7:0]  fwp, frp;
    reg [8:0]  cnt;               // words in the FIFO
    reg [8:0]  used;              // words in the FIFO + reserved by issued reads
    reg [6:0]  r_blen, w_blen;
    wire [6:0] r_res;             // FIFO words the AR being issued will produce
    wire r_hs  = running && rvalid;          // RREADY is always high
    wire w_hs  = wvalid && wready;
    wire ar_hs = arvalid && arready;
    assign rready = 1'b1;
    assign wdata  = fifo[frp];

    // ---- row-sum path (RUN_SUM): beat -> register -> accumulate ----
    // s_left counts the data words left in the current row on the R side
    // (beats arrive in AR order, rows are whole numbers of words).
    reg        s_v, s_last;
    reg [31:0] s_data;
    reg [21:0] s_left;
    reg [31:0] s_acc;
    wire signed [9:0] s_q = $signed(s_data[7:0]) + $signed(s_data[15:8]) +
                            $signed(s_data[23:16]) + $signed(s_data[31:24]);
    wire [31:0] s_tot = s_acc + {{22{s_q[9]}}, s_q};
    wire        s_push = s_v && s_last;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_v <= 1'b0; s_last <= 1'b0; s_data <= 0; s_left <= 0; s_acc <= 0;
        end else if (start) begin
            s_v <= 1'b0; s_last <= 1'b0; s_left <= c_rlen; s_acc <= 0;
        end else begin
            s_v <= r_hs && c_sum;
            if (r_hs && c_sum) begin
                s_data <= rdata;
                s_last <= (s_left == 22'd1);
                s_left <= (s_left == 22'd1) ? c_rlen : s_left - 1'b1;
            end
            if (s_v) s_acc <= s_last ? 32'd0 : s_tot;
        end
    end
    wire        f_we = c_sum ? s_push : r_hs;
    wire [31:0] f_wd = c_sum ? s_tot  : rdata;
    always @(posedge clk) if (f_we) fifo[fwp] <= f_wd;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fwp <= 0; frp <= 0; cnt <= 0; used <= 0;
        end else if (start) begin
            fwp <= 0; frp <= 0; cnt <= 0; used <= 0;
        end else begin
            if (f_we) fwp <= fwp + 1'b1;
            if (w_hs) frp <= frp + 1'b1;
            cnt  <= cnt + {8'd0, f_we} - {8'd0, w_hs};
            used <= used + (ar_hs ? {2'd0, r_res} : 9'd0) - {8'd0, w_hs};
        end
    end

    // ---------------- reader ----------------
    localparam [1:0] RS_IDLE = 2'd0, RS_CALC = 2'd1, RS_AR = 2'd2;
    reg [1:0]  rs;
    reg [31:0] r_row, r_addr;
    reg [21:0] r_left;            // words left in the current row
    reg [15:0] r_rows;            // rows left, current one included
    wire [10:0] r_to4k = (r_addr[11:2] == 10'd0) ? 11'd1024 : {1'b0, (10'd0 - r_addr[11:2])};
    wire [6:0]  r_cap  = (r_to4k < 11'd64) ? r_to4k[6:0] : 7'd64;
    wire [6:0]  r_bw   = (r_left < {15'd0, r_cap}) ? r_left[6:0] : r_cap;
    wire        r_rowend = (r_left == {15'd0, r_blen});   // this burst ends a row
    assign      r_res  = c_sum ? {6'd0, r_rowend} : r_blen;
    wire [9:0]  r_need = {1'b0, used} + {3'd0, r_res};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rs <= RS_IDLE; r_row <= 0; r_addr <= 0; r_left <= 0; r_rows <= 0; r_blen <= 0;
            arvalid <= 1'b0; araddr <= 0; arlen <= 0;
        end else begin
            case (rs)
                RS_IDLE: if (start) begin
                    r_row <= c_src; r_addr <= c_src; r_left <= c_rlen; r_rows <= c_rrows;
                    rs <= RS_CALC;
                end
                RS_CALC: begin r_blen <= r_bw; rs <= RS_AR; end
                RS_AR: begin
                    if (!arvalid) begin
                        if (r_need <= DEPTH) begin
                            arvalid <= 1'b1; araddr <= r_addr; arlen <= {1'b0, r_blen} - 8'd1;
                        end
                    end else if (arready) begin
                        arvalid <= 1'b0;
                        if (r_left == {15'd0, r_blen}) begin
                            if (r_rows == 16'd1) rs <= RS_IDLE;
                            else begin
                                r_rows <= r_rows - 1'b1;
                                r_row  <= r_row + c_rp;
                                r_addr <= r_row + c_rp;
                                r_left <= c_rlen;
                                rs <= RS_CALC;
                            end
                        end else begin
                            r_addr <= r_addr + {23'd0, r_blen, 2'b00};
                            r_left <= r_left - {15'd0, r_blen};
                            rs <= RS_CALC;
                        end
                    end
                end
                default: rs <= RS_IDLE;
            endcase
        end
    end

    // ---------------- writer (posted) ----------------
    localparam [1:0] WS_IDLE = 2'd0, WS_CALC = 2'd1, WS_AW = 2'd2, WS_W = 2'd3;
    reg [1:0]  ws;
    reg [31:0] w_row, w_addr;
    reg [21:0] w_left;
    reg [15:0] w_rows;
    reg [6:0]  w_beat;
    reg [3:0]  b_pend;
    wire [10:0] w_to4k = (w_addr[11:2] == 10'd0) ? 11'd1024 : {1'b0, (10'd0 - w_addr[11:2])};
    wire [6:0]  w_cap  = (w_to4k < 11'd64) ? w_to4k[6:0] : 7'd64;
    wire [6:0]  w_bw   = (w_left < {15'd0, w_cap}) ? w_left[6:0] : w_cap;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ws <= WS_IDLE; w_row <= 0; w_addr <= 0; w_left <= 0; w_rows <= 0;
            w_blen <= 0; w_beat <= 0;
            awvalid <= 1'b0; awaddr <= 0; awlen <= 0; wvalid <= 1'b0; wlast <= 1'b0;
        end else begin
            case (ws)
                WS_IDLE: if (start) begin
                    w_row <= c_dst; w_addr <= c_dst; w_left <= c_wlen; w_rows <= c_wrows;
                    ws <= WS_CALC;
                end
                WS_CALC: begin w_blen <= w_bw; ws <= WS_AW; end
                WS_AW: begin
                    if (!awvalid) begin
                        if (cnt >= {2'd0, w_blen} && b_pend < B_MAX - 1) begin
                            awvalid <= 1'b1; awaddr <= w_addr; awlen <= {1'b0, w_blen} - 8'd1;
                        end
                    end else if (awready) begin
                        awvalid <= 1'b0;
                        wvalid <= 1'b1; wlast <= (w_blen == 7'd1); w_beat <= 7'd1;
                        ws <= WS_W;
                    end
                end
                WS_W: if (wready) begin
                    if (wlast) begin
                        wvalid <= 1'b0; wlast <= 1'b0;
                        if (w_left == {15'd0, w_blen}) begin
                            if (w_rows == 16'd1) ws <= WS_IDLE;
                            else begin
                                w_rows <= w_rows - 1'b1;
                                w_row  <= w_row + c_wp;
                                w_addr <= w_row + c_wp;
                                w_left <= c_wlen;
                                ws <= WS_CALC;
                            end
                        end else begin
                            w_addr <= w_addr + {23'd0, w_blen, 2'b00};
                            w_left <= w_left - {15'd0, w_blen};
                            ws <= WS_CALC;
                        end
                    end else begin
                        wlast  <= (w_beat == w_blen - 7'd1);
                        w_beat <= w_beat + 1'b1;
                    end
                end
                default: ws <= WS_IDLE;
            endcase
        end
    end

    wire b_inc = w_hs && wlast;
    wire b_dec = running && bvalid;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) b_pend <= 4'd0;
        else b_pend <= b_pend + (b_inc ? 4'd1 : 4'd0) - (b_dec ? 4'd1 : 4'd0);
    end

    // ---------------- completion ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            running <= 1'b0; done <= 1'b0;
        end else begin
            done <= 1'b0;
            if (start) running <= 1'b1;
            else if (running && !done && rs == RS_IDLE && ws == WS_IDLE && b_pend == 4'd0) begin
                running <= 1'b0; done <= 1'b1;
            end
        end
    end
endmodule
