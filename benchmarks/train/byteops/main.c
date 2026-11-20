// Byte/halfword-access microbenchmark: none of the other benchmarks
// touch anything narrower than a word, so the tokenizer's lb/lbu/lh/lhu/
// sb/sh tokens (and PicoRV32's sub-word load/store + sign/zero-extend
// paths) have never appeared in PACE's training data before this.

int main(void) {
    volatile char *bytes = (volatile char *)0x00020000;
    volatile short *halfs = (volatile short *)0x00020100;
    int acc = 0;
    for (int i = 0; i < 200; i++) {
        signed char b = (signed char)(i * 37);
        bytes[i % 64] = b;
        acc += bytes[i % 64];

        unsigned char ub = (unsigned char)bytes[(i * 3) % 64];
        acc ^= ub;

        short h = (short)(acc - i);
        halfs[i % 32] = h;
        acc += halfs[i % 32];

        unsigned short uh = (unsigned short)halfs[(i * 5) % 32];
        acc -= uh;
    }
    return acc;
}
