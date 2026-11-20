// Vector dot-product microbenchmark: streaming loads from two arrays,
// one multiply-accumulate per element, one store -- a realistic DSP-ish
// kernel (paper's own train set includes a similarly-shaped Vvadd
// benchmark, Table II), and unlike memstride/ the multiply unit is on
// the hot path together with the memory activity, not isolated from it.

#define N 64

int main(void) {
    volatile int *a = (volatile int *)0x00020000;
    volatile int *b = (volatile int *)0x00020200;
    volatile int *out = (volatile int *)0x00020400;

    for (int i = 0; i < N; i++) {
        a[i] = i - 32;
        b[i] = (i % 7) - 3;
    }

    int acc = 0;
    for (int i = 0; i < N; i++) {
        acc += a[i] * b[i];
        out[i] = acc;
    }
    return acc;
}
