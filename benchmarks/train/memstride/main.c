// Memory-access microbenchmark: strided load/store sweeps at several
// stride widths, minimal ALU work per element. Exercises mem_valid/
// mem_ready/mem_addr activity relative to internal datapath activity.

#define N 64

int main(void) {
    volatile int *mem = (volatile int *)0x00020000;
    int sum = 0;
    for (int stride = 1; stride <= 8; stride++) {
        for (int i = 0; i < N; i += stride)
            mem[i] = i * stride;
        for (int i = 0; i < N; i += stride)
            sum += mem[i];
    }
    return sum;
}
