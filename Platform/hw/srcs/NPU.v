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
//     written back as one TN-byte AXI burst per output row.
//
// Software contract (Platform/sw/project/npu_gemm.h), CUSTOM-0 funct3 = 3:
//   funct7 0: A base, lda      1: B base, ldb      2: C base, ldc
//          3: M | N<<16, K     4: a_off|b_off<<16, out_off|min<<16|max<<24
//          5: mult, shift      6: bias base (0 = none)
//          7: RUN (instruction completes when C is in DDR)
// Rules: A/B/bias base, lda, ldb, K multiple of 4; C base, ldc, N multiple of
// TN; 1 <= M <= 128; 4 <= K <= 2048. Cache coherence is handled in software
// (cbo.clean on A/B, cbo.flush on C before RUN).
//////////////////////////////////////////////////////////////////////////////

module NPU #(
    parameter TM    = 4,      // A rows in parallel
    parameter TN    = 8,      // B rows (output columns) in parallel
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
    output reg [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output reg M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output reg [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output reg M_AXI_WLAST,
    output reg M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    output reg [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output reg M_AXI_ARVALID,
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

    localparam [2:0] FUNCT3_GEMM = 3'd3;

    // ------------------------------------------------------------------
    // Fixed AXI attributes
    // ------------------------------------------------------------------
    assign M_AXI_AWLEN   = TNW - 1;
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_WSTRB   = 4'b1111;
    assign M_AXI_BREADY  = 1'b1;

    reg  [7:0] ar_len_r;
    assign M_AXI_ARLEN   = ar_len_r;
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
    reg [15:0] cfg_n;
    reg [11:0] cfg_k;
    reg signed [15:0] cfg_aoff, cfg_boff, cfg_ooff;
    reg signed [ 7:0] cfg_amin, cfg_amax;
    reg signed [31:0] cfg_mult;
    reg [ 4:0] cfg_ls, cfg_rs;      // left / right shift derived from shift

    wire [KW_W:0]  kw_total = cfg_k[11:2];                 // K/4 (1..512)
    wire [12:0]    nt_total = cfg_n[15:3];                 // N/TN (TN = 8)
    wire [7:0]     mt_total = (cfg_m + TM - 1) / TM;       // ceil(M/TM)

    // ------------------------------------------------------------------
    // CPU command handling / top-level run control
    // ------------------------------------------------------------------
    reg running;       // RUN in progress
    reg run_pulse;     // 1-cycle kick to the engines

    wire all_done;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            NPU_out   <= 32'd0;
            NPU_done  <= 1'b0;
            running   <= 1'b0;
            run_pulse <= 1'b0;
            cfg_a <= 0; cfg_lda <= 0; cfg_b <= 0; cfg_ldb <= 0;
            cfg_c <= 0; cfg_ldc <= 0; cfg_bias <= 0;
            cfg_m <= 0; cfg_n <= 0; cfg_k <= 0;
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
            end else if (NPU_start) begin
                NPU_out <= 32'd0;
                if (funct3_i[2:0] == FUNCT3_GEMM) begin
                    case (funct7_i[2:0])
                        3'd0: begin cfg_a <= rs1_i; cfg_lda <= rs2_i; NPU_done <= 1'b1; end
                        3'd1: begin cfg_b <= rs1_i; cfg_ldb <= rs2_i; NPU_done <= 1'b1; end
                        3'd2: begin cfg_c <= rs1_i; cfg_ldc <= rs2_i; NPU_done <= 1'b1; end
                        3'd3: begin
                            cfg_m <= rs1_i[7:0]; cfg_n <= rs1_i[31:16]; cfg_k <= rs2_i[11:0];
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
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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
                     RS_NEXT = 3'd4, RS_WAIT = 3'd5, RS_DONE = 3'd6;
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

    assign M_AXI_RREADY = (rs == RS_R);

    wire [10:0] words_to_4k = (rd_addr[11:2] == 10'd0) ? 11'd1024
                                                       : {1'b0, (10'd0 - rd_addr[11:2])};
    wire [10:0] cap64       = (words_to_4k > 11'd64) ? 11'd64 : words_to_4k;
    wire [10:0] burst_words = (rd_rem < cap64) ? rd_rem : cap64;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rs <= RS_IDLE; job <= JOB_A; rd_m <= 0; rd_j <= 0; rd_t <= 0;
            rd_row_base <= 0; rd_addr <= 0; rd_rem <= 0; rd_ptr <= 0; rd_beat <= 0;
            M_AXI_ARVALID <= 1'b0; M_AXI_ARADDR <= 0; ar_len_r <= 0;
            rd_we_a <= 0; rd_we_b <= 0; rd_we_bias <= 0; rd_wdata <= 0;
            rd_bank_a <= 0; rd_addr_a <= 0; rd_bank_b <= 0; rd_addr_b <= 0;
            rd_bias_set <= 0; rd_bias_idx <= 0; rd_cur_set <= 0; rd_set_done_r <= 0;
            rd_done_set <= 0; rd_done_tile <= 0;
        end else begin
            rd_we_a <= 1'b0; rd_we_b <= 1'b0; rd_we_bias <= 1'b0;
            rd_set_done_r <= 1'b0;
            case (rs)
                RS_IDLE: if (run_pulse) begin
                    job <= JOB_A; rd_m <= 0; rd_t <= 0; rd_cur_set <= 0;
                    rd_addr <= cfg_a; rd_rem <= {1'b0, kw_total}; rd_ptr <= 0;
                    rs <= RS_AR;
                end
                RS_AR: begin
                    if (!M_AXI_ARVALID) begin
                        M_AXI_ARVALID <= 1'b1;
                        M_AXI_ARADDR  <= rd_addr;
                        ar_len_r      <= burst_words[7:0] - 8'd1;
                    end else if (M_AXI_ARREADY) begin
                        M_AXI_ARVALID <= 1'b0;
                        rd_addr <= rd_addr + {burst_words, 2'b00};
                        rd_rem  <= rd_rem - burst_words;
                        rd_beat <= 0;
                        rs <= RS_R;
                    end
                end
                RS_R: if (M_AXI_RVALID) begin
                    rd_wdata <= M_AXI_RDATA;
                    case (job)
                        JOB_A: begin
                            rd_we_a   <= 1'b1;
                            rd_bank_a <= rd_m[TMI_W-1:0];
                            rd_addr_a <= {rd_m[TMI_W +: SLOT_W], rd_ptr[KW_W-1:0]};
                        end
                        JOB_B: begin
                            rd_we_b   <= 1'b1;
                            rd_bank_b <= rd_j;
                            rd_addr_b <= {rd_cur_set, rd_ptr[KW_W-1:0]};
                        end
                        default: begin
                            rd_we_bias  <= 1'b1;
                            rd_bias_set <= rd_cur_set;
                            rd_bias_idx <= rd_ptr[TNI_W-1:0];
                        end
                    endcase
                    rd_ptr  <= rd_ptr + 1'b1;
                    rd_beat <= rd_beat + 1'b1;
                    if (M_AXI_RLAST) rs <= (rd_rem == 0) ? RS_NEXT : RS_AR;
                end
                RS_NEXT: begin
                    // pick the next row job
                    rd_ptr <= 0;
                    case (job)
                        JOB_A: begin
                            if (rd_m + 1 < cfg_m) begin
                                rd_m <= rd_m + 1'b1;
                                rd_addr <= cfg_a + (rd_m + 1) * cfg_lda[15:0];
                                rd_rem <= {1'b0, kw_total};
                                rs <= RS_AR;
                            end else begin
                                rd_row_base <= cfg_b;
                                rs <= RS_WAIT;   // start tile 0
                            end
                        end
                        JOB_B: begin
                            if (rd_j != TN - 1) begin
                                rd_j <= rd_j + 1'b1;
                                rd_addr <= rd_row_base + (rd_j + 1) * cfg_ldb[15:0];
                                rd_rem <= {1'b0, kw_total};
                                rs <= RS_AR;
                            end else if (cfg_bias != 32'd0) begin
                                job <= JOB_BIAS;
                                rd_addr <= cfg_bias + {rd_t, 5'b0};  // t*TN*4 (TN = 8)
                                rd_rem <= TN;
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
                        rd_addr <= rd_row_base; rd_rem <= {1'b0, kw_total};
                        rs <= RS_AR;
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
    reg signed [21:0] psum  [0:TM-1][0:TN-1];   // 4-lane dot product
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
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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
    reg signed [31:0] q0_x, q1_x;
    reg signed [63:0] q2_p, q3_p;
    reg signed [31:0] q4_s, q5_r;
    reg        [7:0]  q6_b;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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
                q0_addr <= cfg_c + dr_m * cfg_ldc[15:0] + {sh_t, 3'b000};   // + t*TN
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
            q1_v <= q0_v; q1_eor <= q0_eor; q1_wr <= q0_wr; q1_addr <= q0_addr;
            q1_x <= q0_x <<< cfg_ls;
            // q2/q3: 64-bit product (two register stages for DSP inference)
            q2_v <= q1_v; q2_eor <= q1_eor; q2_wr <= q1_wr; q2_addr <= q1_addr;
            q2_p <= q1_x * cfg_mult;
            q3_v <= q2_v; q3_eor <= q2_eor; q3_wr <= q2_wr; q3_addr <= q2_addr;
            q3_p <= q2_p;
            // q4: SaturatingRoundingDoublingHighMul: (p + nudge) / 2^31, trunc toward 0
            q4_v <= q3_v; q4_eor <= q3_eor; q4_wr <= q3_wr; q4_addr <= q3_addr;
            begin : srdhm
                reg signed [63:0] s;
                s = q3_p + (q3_p[63] ? (64'sd1 - 64'sd1073741824) : 64'sd1073741824);
                s = s + (s[63] ? 64'sd2147483647 : 64'sd0);
                q4_s <= s[62:31];
            end
            // q5: RoundingDivideByPOT(q4_s, rs)
            q5_v <= q4_v; q5_eor <= q4_eor; q5_wr <= q4_wr; q5_addr <= q4_addr;
            begin : rdbpot
                reg signed [31:0] mask, rem, thr;
                mask = (32'sd1 <<< cfg_rs) - 32'sd1;
                rem  = q4_s & mask;
                thr  = (mask >>> 1) + (q4_s[31] ? 32'sd1 : 32'sd0);
                q5_r <= (q4_s >>> cfg_rs) + ((rem > thr) ? 32'sd1 : 32'sd0);
            end
            // q6: output offset + clamp
            q6_v <= q5_v; q6_eor <= q5_eor; q6_wr <= q5_wr; q6_addr <= q5_addr;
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
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rows_in_flight <= 0;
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
    reg [3:0]      wf_wp, wf_rp;
    wire           wf_push = q6_v && q6_eor;
    wire           wf_pop;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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
                wf_wp <= wf_wp + 1'b1;
            end
            if (wf_pop) wf_rp <= wf_rp + 1'b1;
            wf_count <= wf_count + (wf_push ? 5'd1 : 5'd0) - (wf_pop ? 5'd1 : 5'd0);
        end
    end

    // ------------------------------------------------------------------
    // AXI writer: one TN-byte burst per output row
    // ------------------------------------------------------------------
    localparam [1:0] WS_IDLE = 2'd0, WS_AW = 2'd1, WS_W = 2'd2, WS_B = 2'd3;
    reg [1:0] ws;
    reg [8*TN-1:0] w_data;
    reg [TNI_W-1:0] w_beat;
    reg ws_pop;
    assign wf_pop = ws_pop;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ws <= WS_IDLE; ws_pop <= 0; w_data <= 0; w_beat <= 0;
            M_AXI_AWVALID <= 0; M_AXI_AWADDR <= 0;
            M_AXI_WVALID <= 0; M_AXI_WDATA <= 0; M_AXI_WLAST <= 0;
        end else begin
            ws_pop <= 1'b0;
            case (ws)
                WS_IDLE: if (wf_count != 0 && !ws_pop) begin
                    ws_pop <= 1'b1;
                    if (wf_wr[wf_rp]) begin
                        M_AXI_AWVALID <= 1'b1;
                        M_AXI_AWADDR  <= wf_addr[wf_rp];
                        w_data <= wf_data[wf_rp];
                        ws <= WS_AW;
                    end
                end
                WS_AW: if (M_AXI_AWREADY) begin
                    M_AXI_AWVALID <= 1'b0;
                    M_AXI_WVALID  <= 1'b1;
                    M_AXI_WDATA   <= w_data[31:0];
                    M_AXI_WLAST   <= (TNW == 1);
                    w_beat <= 1;
                    ws <= WS_W;
                end
                WS_W: if (M_AXI_WREADY) begin
                    if (M_AXI_WLAST) begin
                        M_AXI_WVALID <= 1'b0;
                        M_AXI_WLAST  <= 1'b0;
                        ws <= WS_B;
                    end else begin
                        M_AXI_WDATA <= w_data[32*w_beat +: 32];
                        M_AXI_WLAST <= (w_beat == TNW - 1);
                        w_beat <= w_beat + 1'b1;
                    end
                end
                WS_B: if (M_AXI_BVALID) ws <= WS_IDLE;
                default: ws <= WS_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // Completion
    // ------------------------------------------------------------------
    assign all_done = !rd_busy && !cp_active && !cp_in_tile &&
                      !p_v && !s1_v && !s2_v && !s3_v && !sh_busy && !dr_active &&
                      !q0_v && !q1_v && !q2_v && !q3_v && !q4_v && !q5_v && !q6_v &&
                      (wf_count == 0) && (ws == WS_IDLE) && !ws_pop;
endmodule
