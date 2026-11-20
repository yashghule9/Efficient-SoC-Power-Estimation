// Self-contained top-level testbench: PicoRV32 + sim_memory.
// Runs standalone under both Icarus (`vvp`) and Verilator (`--binary`).
//
// Plusargs:
//   +firmware=<path>     Verilog-hex memory image, rebased to address 0
//                         (see scripts/build_riscv_test.sh)
//   +trace                enable waveform dump (trace.vcd / trace.fst)
//   +max_cycles=<N>       simulation timeout (default 2,000,000 cycles)
//
// Parameters (RECALL config space, scripts/run_recall_config.sh):
//   BARREL_SHIFTER, TWO_CYCLE_ALU, ENABLE_FAST_MUL, ENABLE_REGS_DUALPORT --
//   genuine PicoRV32 microarchitecture knobs (not ISA-affecting), overridable
//   at Verilator build time via -GPARAM=value. Defaults below match every
//   non-RECALL build's prior hardcoded values exactly, so the SCOPE/PACE
//   pipeline is unaffected unless these are explicitly overridden.

`timescale 1ns / 1ps

module top #(
    parameter BARREL_SHIFTER = 0,
    parameter TWO_CYCLE_ALU = 0,
    parameter ENABLE_FAST_MUL = 0,
    parameter ENABLE_REGS_DUALPORT = 1
);
    reg clk = 0;
    reg resetn = 0;
    wire trap;

    always #5 clk = ~clk;

    initial begin
        resetn = 0;
        repeat (10) @(posedge clk);
        resetn = 1;
    end

    wire        mem_valid;
    wire        mem_instr;
    wire        mem_ready;
    wire [31:0] mem_addr;
    wire [31:0] mem_wdata;
    wire [3:0]  mem_wstrb;
    wire [31:0] mem_rdata;
    wire        sim_done;
    wire        sim_pass;

    picorv32 #(
        .PROGADDR_RESET       (32'h0000_0000),
        .PROGADDR_IRQ         (32'h0000_0010),
        .ENABLE_MUL           (1),
        .ENABLE_DIV           (1),
        .ENABLE_IRQ           (0),
        .ENABLE_COUNTERS      (1),
        .BARREL_SHIFTER       (BARREL_SHIFTER),
        .TWO_CYCLE_ALU        (TWO_CYCLE_ALU),
        .ENABLE_FAST_MUL      (ENABLE_FAST_MUL),
        .ENABLE_REGS_DUALPORT (ENABLE_REGS_DUALPORT)
    ) cpu (
        .clk      (clk),
        .resetn   (resetn),
        .trap     (trap),
        .mem_valid(mem_valid),
        .mem_instr(mem_instr),
        .mem_ready(mem_ready),
        .mem_addr (mem_addr),
        .mem_wdata(mem_wdata),
        .mem_wstrb(mem_wstrb),
        .mem_rdata(mem_rdata)
    );

    sim_memory mem (
        .clk      (clk),
        .resetn   (resetn),
        .mem_valid(mem_valid),
        .mem_ready(mem_ready),
        .mem_addr (mem_addr),
        .mem_wdata(mem_wdata),
        .mem_wstrb(mem_wstrb),
        .mem_rdata(mem_rdata),
        .sim_done (sim_done),
        .sim_pass (sim_pass)
    );

    integer max_cycles;
    integer cyc;

    initial begin
        if (!$value$plusargs("max_cycles=%d", max_cycles))
            max_cycles = 2_000_000;
        cyc = 0;
    end

    initial begin
        if ($test$plusargs("trace")) begin
            $dumpfile("trace.vcd");
            $dumpvars(0, top);
        end
    end

    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (sim_done) begin
            if (sim_pass) $display("RISCV_TEST: PASS (%0d cycles)", cyc);
            else          $display("RISCV_TEST: FAIL (%0d cycles)", cyc);
            $finish;
        end
        if (trap) begin
            // For our own microbenchmarks (benchmarks/common/start.S), an
            // `ebreak` after main() returns is the expected, clean end of
            // run -- not a failure. riscv-tests-style binaries that rely on
            // tohost signal completion via sim_done above instead.
            $display("TRAP: run complete (%0d cycles)", cyc);
            $finish;
        end
        if (cyc >= max_cycles) begin
            $display("TIMEOUT after %0d cycles", cyc);
            $finish;
        end
    end
endmodule
