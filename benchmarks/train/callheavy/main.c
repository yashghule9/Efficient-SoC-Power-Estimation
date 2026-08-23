// Call/return-heavy microbenchmark (recursive Fibonacci): exercises
// JAL/JALR and stack-pointer-relative memory activity much more than
// arith/branchy/memstride do.

static int fib(int n) {
    if (n < 2)
        return n;
    return fib(n - 1) + fib(n - 2);
}

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    int result = 0;
    for (int i = 0; i < 12; i++) {
        result += fib(i);
        mem[i] = result;
    }
    return result;
}
