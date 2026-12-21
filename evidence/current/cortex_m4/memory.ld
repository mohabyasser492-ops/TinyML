ENTRY(reset)
MEMORY {
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 16K
  SRAM  (rw)  : ORIGIN = 0x20000000, LENGTH = 4K
}
stack_top = ORIGIN(SRAM) + LENGTH(SRAM);
SECTIONS {
  .vectors : { KEEP(*(.vectors)) } > FLASH
  .text : { *(.text*) *(.rodata*) } > FLASH
  .ARM.exidx : { *(.ARM.exidx*) } > FLASH
  .model : { . = ALIGN(4); model = .; . += 1952; } > FLASH
  .bss (NOLOAD) : { *(.bss*) *(COMMON) . = ALIGN(4); } > SRAM
  /DISCARD/ : { *(.comment*) *(.note*) }
}
