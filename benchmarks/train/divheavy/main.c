// Divide-heavy microbenchmark. Our other benchmarks only exercise the
// multiply unit (mulh, including GCC's constant-division trick for
// %3/%5) -- dividing by a *loop variable* instead of a compile-time
// constant forces real div/rem instructions the compiler can't optimize
// away, giving the muldiv block real divide-side training signal.

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    int acc = 1000000;
    for (int i = 1; i <= 100; i++) {
        acc = acc / i;
        acc = acc + (1000 % (i + 1));
        if (acc < 10)
            acc = 1000000 - i;
        mem[i % 8] = acc;
    }
    return acc;
}
