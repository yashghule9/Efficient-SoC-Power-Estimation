// Arithmetic-heavy microbenchmark: dense ALU + mul/div activity, minimal
// control flow. Exercises the "muldiv" block hard relative to "core".

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    int a = 1, b = 2, c = 3;
    for (int i = 0; i < 150; i++) {
        a = a + b * c - (a >> 1);
        b = b ^ (c << 2);
        c = (c * 3 + 7) / (i % 4 + 1);
        mem[0] = a;
    }
    return a + b + c;
}
