/* Linker script for PicoRV32 bare-metal microbenchmarks.
 * Matches PROGADDR_RESET = 0x00000000 (PicoRV32 default) and
 * rtl/sim/sim_memory.v's BASE = 0x00000000. */

OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY {
	RAM (rwx) : ORIGIN = 0x00000000, LENGTH = 1M
}

SECTIONS {
	. = 0x00000000;
	.text : {
		*(.text.start)
		*(.text*)
	} > RAM
	.rodata : { *(.rodata*) } > RAM
	.data   : { *(.data*)   } > RAM
	.bss    : { *(.bss*) *(COMMON) } > RAM

	_stack_top = ORIGIN(RAM) + LENGTH(RAM) - 16;
}
