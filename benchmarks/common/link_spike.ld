/* Spike-specific linker script for our microbenchmarks.
 *
 * Spike reserves low memory ([0, 0x1000)) for its debug ROM/CLINT and
 * refuses to also map target RAM there, unlike PicoRV32 (PROGADDR_RESET
 * defaults to 0x0, which is what benchmarks/common/link.ld targets for
 * the RTL simulation path). Rather than touch the already-validated RTL
 * pipeline's base address, this is the same start.S/main.c linked at
 * 0x00010000 instead -- purely a Spike memory-map accommodation, not a
 * behavioral difference.
 */

OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY {
	RAM (rwx) : ORIGIN = 0x00010000, LENGTH = 1M
}

SECTIONS {
	. = 0x00010000;
	.text : {
		*(.text.start)
		*(.text*)
	} > RAM
	.rodata : { *(.rodata*) } > RAM
	.data   : { *(.data*)   } > RAM
	.bss    : { *(.bss*) *(COMMON) } > RAM

	_stack_top = ORIGIN(RAM) + LENGTH(RAM) - 16;
}
