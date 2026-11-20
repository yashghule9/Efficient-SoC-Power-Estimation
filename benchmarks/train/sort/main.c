// Sort microbenchmark: bubble sort over an in-memory array. Unlike
// branchy/ (which branches only on the loop counter), every comparison
// here branches on a *loaded value* -- a realistic branch/memory
// interaction none of the other benchmarks exercise, closer to the
// paper's own Sort-style workloads (Table II) than our synthetic ones.

#define N 24

int main(void) {
    volatile int *arr = (volatile int *)0x00020000;
    unsigned int seed = 2463534242u;
    for (int i = 0; i < N; i++) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        arr[i] = (int)(seed % 1000) - 500;
    }
    for (int pass = 0; pass < N - 1; pass++) {
        int swapped = 0;
        for (int i = 0; i < N - 1 - pass; i++) {
            int a = arr[i];
            int b = arr[i + 1];
            if (a > b) {
                arr[i] = b;
                arr[i + 1] = a;
                swapped = 1;
            }
        }
        if (!swapped)
            break;
    }
    int sum = 0;
    for (int i = 0; i < N; i++)
        sum += arr[i] * (i + 1);
    return sum;
}
