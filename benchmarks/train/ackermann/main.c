// Ackermann microbenchmark: deeply nested, data-dependent recursion
// (thousands of calls, stack depth in the hundreds). Stresses call/return
// and stack traffic far more than callheavy/ (Fibonacci) does, with
// branches decided by the recursion's own arguments.

static int ack(int m, int n) {
    if (m == 0)
        return n + 1;
    if (n == 0)
        return ack(m - 1, 1);
    return ack(m - 1, ack(m, n - 1));
}

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    int total = 0;
    for (int m = 0; m <= 3; m++) {
        for (int n = 0; n <= 3; n++) {
            int r = ack(m, n);
            mem[(m * 4 + n) % 16] = r;
            total += r;
        }
    }
    return total;
}
