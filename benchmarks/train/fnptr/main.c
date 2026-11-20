// Indirect-call microbenchmark: dispatches through a table of function
// pointers, mixing indirect calls (JALR through a register) with direct
// calls and small per-callee work. Exercises the call path that
// direct-call benchmarks never use.

typedef int (*op_t)(int, int);

static int op_add(int a, int b) { return a + b; }
static int op_sub(int a, int b) { return a - b; }
static int op_xor(int a, int b) { return a ^ b; }
static int op_mix(int a, int b) { return (a << 1) ^ (b >> 1); }

static op_t ops[4] = { op_add, op_sub, op_xor, op_mix };

static int apply(int which, int a, int b) {
    return ops[which & 3](a, b);
}

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    int acc = 1;
    for (int i = 0; i < 300; i++) {
        acc = apply(i, acc, i + 7);
        if (i % 5 == 0)
            acc = op_sub(acc, i);
        mem[i % 16] = acc;
    }
    return acc;
}
