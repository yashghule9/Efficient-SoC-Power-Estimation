// Recursive tree microbenchmark: builds and sums a complete binary tree
// stored in an array, with recursive build and recursive traversal. Deep
// call/return nesting with a loaded value per frame -- stresses JAL/JALR,
// stack frames, and data-dependent loads, unlike callheavy/ (Fibonacci).

#define DEPTH 7
#define NODES ((1 << DEPTH) - 1)

static int build(volatile int *tree, int idx, int depth, int value) {
    if (depth == 0)
        return 0;
    tree[idx] = value;
    build(tree, 2 * idx + 1, depth - 1, value + 3);
    build(tree, 2 * idx + 2, depth - 1, value * 2 - 1);
    return 0;
}

static int sum(volatile int *tree, int idx, int depth) {
    if (depth == 0)
        return 0;
    return tree[idx] + sum(tree, 2 * idx + 1, depth - 1) + sum(tree, 2 * idx + 2, depth - 1);
}

int main(void) {
    volatile int *tree = (volatile int *)0x00020000;
    int total = 0;
    for (int round = 0; round < 6; round++) {
        build(tree, 0, DEPTH, round + 1);
        total += sum(tree, 0, DEPTH);
    }
    return total;
}
