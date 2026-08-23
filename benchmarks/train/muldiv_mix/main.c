// Mixed multiply/divide microbenchmark with varying operand magnitude
// and sign (unlike arith/, which uses small positive loop-derived
// values) -- more diverse muldiv operand patterns for training.

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    int a = 123456, b = -789, acc = 0;
    for (int i = 1; i <= 120; i++) {
        int x = a * i - b;
        int y = x / (i + 1);
        int z = x % (i + 3);
        acc += y - z;
        a = a ^ (b + i);
        b = (b * 3) / (i + 2);
        mem[i % 8] = acc;
    }
    return acc;
}
