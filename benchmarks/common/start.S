// Minimal reset entry for PicoRV32 bare-metal microbenchmarks.
// No CSR/trap-vector setup (PicoRV32 doesn't implement the standard
// privileged spec) -- just set up the stack and jump to main(). main()
// returning executes `ebreak`, which PicoRV32 reports on its `trap`
// output; rtl/sim/top.v treats that as a clean run completion.

	.section .text.start
	.global _start
_start:
	la sp, _stack_top
	call main
	ebreak
1:	j 1b
