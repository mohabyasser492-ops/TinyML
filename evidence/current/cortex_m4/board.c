#include "tiny.h"

// The host places one input image here before releasing the emulated core.
uint8_t image[64] __attribute__((used));
uint8_t scratch[H1+H2];
int32_t scores[10];
volatile uint32_t predicted;

// Replace this section's bytes with the output from each fresh training run.
extern const uint8_t model[1952];

__attribute__((naked,noreturn,used)) void halt(void) {
    __asm__ volatile("bkpt #0");
}
__attribute__((noreturn,used)) void reset(void) {
    __asm__ volatile("" ::: "memory");
    predicted = tiny_predict(model, image, H1, H2, BITS, scratch, scores);
    halt();
}
extern unsigned int stack_top;
__attribute__((section(".vectors"),used))
const uintptr_t vectors[16] = {(uintptr_t)&stack_top, (uintptr_t)&reset};
