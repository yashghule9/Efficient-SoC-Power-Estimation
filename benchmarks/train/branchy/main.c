// Control-flow-heavy microbenchmark: chained conditionals with an
// input-dependent path, no multiply/divide. Exercises the "core" block's
// branch/PC logic with little "muldiv" activity -- a useful contrast to
// arith/ for testing whether SCOPE shares or separates proxies correctly.

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    int acc = 0;
    for (int i = 0; i < 300; i++) {
        if (i % 2 == 0) {
            acc += i;
        } else if (i % 3 == 0) {
            acc -= i;
        } else if (i % 5 == 0) {
            acc += (acc << 1);
        } else {
            acc ^= i;
        }
        if (acc < 0)
            acc = -acc;
        mem[i % 8] = acc;
    }
    return acc;
}
