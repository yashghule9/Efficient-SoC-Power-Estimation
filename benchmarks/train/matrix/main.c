// Small fixed-size matrix multiply: triple-nested loop, multiply-
// accumulate on the inner loop, strided-ish row/column memory access on
// the outer two -- a realistic mul+memory combination (paper's own
// workload sets include matrix multiplication, e.g. Table II's
// MatrixAdd/Gemmini benchmarks) structurally unlike muldiv_mix/ (which
// is a flat loop with no nested addressing) or memstride/ (which has no
// multiply on its hot path).

#define DIM 6

int main(void) {
    volatile int *A = (volatile int *)0x00020000;
    volatile int *B = (volatile int *)0x00020100;
    volatile int *C = (volatile int *)0x00020200;

    for (int i = 0; i < DIM; i++) {
        for (int j = 0; j < DIM; j++) {
            A[i * DIM + j] = i - j;
            B[i * DIM + j] = (i == j) ? 2 : 1;
        }
    }

    for (int i = 0; i < DIM; i++) {
        for (int j = 0; j < DIM; j++) {
            int sum = 0;
            for (int k = 0; k < DIM; k++)
                sum += A[i * DIM + k] * B[k * DIM + j];
            C[i * DIM + j] = sum;
        }
    }

    int trace = 0;
    for (int i = 0; i < DIM; i++)
        trace += C[i * DIM + i];
    return trace;
}
