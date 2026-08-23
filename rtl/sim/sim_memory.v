// Minimal synchronous byte-addressable memory model for driving PicoRV32
// in simulation, with riscv-tests-compatible `tohost` pass/fail detection.
//
// Loads a Verilog-hex memory image (rebased to address 0, see
// scripts/build_riscv_test.sh) via the `+firmware=<path>` plusarg, and
// watches for a write to TOHOST_ADDR: a write of 32'h1 means the test
// suite reports PASS, anything else encodes a failing test number.

`timescale 1ns / 1ps

module sim_memory #(
    parameter integer MEM_BYTES     = 1 << 20,        // 1 MiB addressable window
    parameter [31:0]  BASE          = 32'h0000_0000,  // matches PROGADDR_RESET default
    parameter [31:0]  TOHOST_ADDR   = 32'h8000_1000    // riscv-tests convention; unused unless BASE is rebased to match it
) (
    input  wire        clk,
    input  wire        resetn,
    input  wire        mem_valid,
    output reg         mem_ready,
    input  wire [31:0] mem_addr,
    input  wire [31:0] mem_wdata,
    input  wire [3:0]  mem_wstrb,
    output reg  [31:0] mem_rdata,
    output reg         sim_done,
    output reg         sim_pass
);
    reg [7:0] mem [0:MEM_BYTES-1];
    integer i;

    reg [1023:0] firmware_file;
    wire [31:0] local_addr = mem_addr - BASE;

    initial begin
        for (i = 0; i < MEM_BYTES; i = i + 1)
            mem[i] = 8'h00;
        if ($value$plusargs("firmware=%s", firmware_file))
            $readmemh(firmware_file, mem);
        mem_ready = 0;
        sim_done  = 0;
        sim_pass  = 0;
    end

    always @(posedge clk) begin
        mem_ready <= 0;
        if (!resetn) begin
            sim_done <= 0;
            sim_pass <= 0;
        end else if (mem_valid && !mem_ready) begin
            mem_ready <= 1;
            mem_rdata <= {mem[local_addr+3], mem[local_addr+2], mem[local_addr+1], mem[local_addr+0]};

            if (mem_wstrb[0]) mem[local_addr+0] <= mem_wdata[7:0];
            if (mem_wstrb[1]) mem[local_addr+1] <= mem_wdata[15:8];
            if (mem_wstrb[2]) mem[local_addr+2] <= mem_wdata[23:16];
            if (mem_wstrb[3]) mem[local_addr+3] <= mem_wdata[31:24];

            if (mem_wstrb != 4'b0000 && mem_addr == TOHOST_ADDR) begin
                sim_done <= 1;
                sim_pass <= (mem_wdata == 32'h1);
                if (mem_wdata != 32'h1)
                    $display("tohost FAIL code: %0d", mem_wdata >> 1);
            end
        end
    end
endmodule
