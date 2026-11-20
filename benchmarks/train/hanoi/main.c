// Towers-of-Hanoi microbenchmark: many short recursive calls, each doing
// a single store and a counter update. Call-dense with very little work per
// call, so the call/return overhead dominates the activity profile.

static volatile int *mem = (volatile int *)0x00020000;
static int moves = 0;

static void hanoi(int n, int from, int to, int via) {
    if (n == 0)
        return;
    hanoi(n - 1, from, via, to);
    mem[moves % 16] = from * 3 + to;
    moves++;
    hanoi(n - 1, via, to, from);
}

int main(void) {
    hanoi(9, 0, 2, 1);
    return moves;
}

