// Bit-manipulation microbenchmark: shifts, rotates-by-hand, and masks.
// Exercises the shift/logic datapath with very little arithmetic or
// control-flow activity -- another contrast case for proxy sharing.

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    unsigned int x = 0x12345678u;
    for (int i = 0; i < 200; i++) {
        x = (x << 3) | (x >> 29);
        x ^= (x >> 7);
        x &= 0xFFFF00FFu;
        x |= (unsigned int)(i & 0xFF);
        mem[i % 4] = (int)x;
    }
    return (int)x;
}
