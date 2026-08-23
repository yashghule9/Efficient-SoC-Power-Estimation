// First pipeline smoke-test microbenchmark: a short mix of arithmetic,
// modulo branches, and strided memory stores -- enough activity to prove
// the compile -> simulate -> trace chain, not a real training benchmark.

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    int sum = 0;
    for (int i = 0; i < 200; i++) {
        sum += i * 3;
        if (i % 7 == 0)
            sum -= i;
        mem[i % 16] = sum;
    }
    return sum;
}
