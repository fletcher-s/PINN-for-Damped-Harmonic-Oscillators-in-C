#include "tensor.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <assert.h>
#include <time.h>

/* Lifecycle */

Tensor *tensor_alloc(size_t rows, size_t cols) {
    Tensor *t  = malloc(sizeof(Tensor));
    t->data    = malloc(rows * cols * sizeof(double));
    t->rows    = rows;
    t->cols    = cols;
    return t;
}

Tensor *tensor_zeros(size_t rows, size_t cols) {
    Tensor *t = tensor_alloc(rows, cols);
    memset(t->data, 0, rows * cols * sizeof(double));
    return t;
}

/* Box-Muller for N(0,1), scaled by Xavier factor sqrt(2/(fan_in+fan_out)) */
Tensor *tensor_rand(size_t rows, size_t cols, double scale) {
    static int seeded = 0;
    if (!seeded) { srand((unsigned)time(NULL)); seeded = 1; }

    Tensor *t = tensor_alloc(rows, cols);
    for (size_t i = 0; i < rows * cols; i += 2) {
        double u1 = ((double)rand() + 1.0) / ((double)RAND_MAX + 2.0);
        double u2 = ((double)rand() + 1.0) / ((double)RAND_MAX + 2.0);
        double z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
        double z1 = sqrt(-2.0 * log(u1)) * sin(2.0 * M_PI * u2);
        t->data[i]     = z0 * scale;
        if (i + 1 < rows * cols) t->data[i + 1] = z1 * scale;
    }
    return t;
}

Tensor *tensor_copy(const Tensor *src) {
    Tensor *t = tensor_alloc(src->rows, src->cols);
    memcpy(t->data, src->data, src->rows * src->cols * sizeof(double));
    return t;
}

void tensor_free(Tensor *t) {
    if (t) { free(t->data); free(t); }
}

/* Basic operations */

void tensor_fill(Tensor *t, double val) {
    for (size_t i = 0; i < t->rows * t->cols; i++) t->data[i] = val;
}

void tensor_add(const Tensor *a, const Tensor *b, Tensor *out) {
    assert(a->rows == b->rows && a->cols == b->cols);
    for (size_t i = 0; i < a->rows * a->cols; i++)
        out->data[i] = a->data[i] + b->data[i];
    out->rows = a->rows; out->cols = a->cols;
}

void tensor_sub(const Tensor *a, const Tensor *b, Tensor *out) {
    assert(a->rows == b->rows && a->cols == b->cols);
    for (size_t i = 0; i < a->rows * a->cols; i++)
        out->data[i] = a->data[i] - b->data[i];
    out->rows = a->rows; out->cols = a->cols;
}

void tensor_mul(const Tensor *a, const Tensor *b, Tensor *out) {
    assert(a->rows == b->rows && a->cols == b->cols);
    for (size_t i = 0; i < a->rows * a->cols; i++)
        out->data[i] = a->data[i] * b->data[i];
    out->rows = a->rows; out->cols = a->cols;
}

void tensor_scale(const Tensor *a, double s, Tensor *out) {
    for (size_t i = 0; i < a->rows * a->cols; i++)
        out->data[i] = a->data[i] * s;
    out->rows = a->rows; out->cols = a->cols;
}

/* C = A (m×k) @ B (k×n)  →  out must be (m×n) */
void tensor_matmul(const Tensor *a, const Tensor *b, Tensor *out) {
    assert(a->cols == b->rows);
    size_t m = a->rows, k = a->cols, n = b->cols;
    tensor_fill(out, 0.0);
    for (size_t i = 0; i < m; i++)
        for (size_t p = 0; p < k; p++) {
            double aip = tensor_get(a, i, p);
            for (size_t j = 0; j < n; j++)
                out->data[i * n + j] += aip * tensor_get(b, p, j);
        }
    out->rows = m; out->cols = n;
}

void tensor_T(const Tensor *a, Tensor *out) {
    for (size_t i = 0; i < a->rows; i++)
        for (size_t j = 0; j < a->cols; j++)
            tensor_set(out, j, i, tensor_get(a, i, j));
    out->rows = a->cols; out->cols = a->rows;
}

Tensor *tensor_matmul_new(const Tensor *a, const Tensor *b) {
    Tensor *out = tensor_zeros(a->rows, b->cols);
    tensor_matmul(a, b, out);
    return out;
}

Tensor *tensor_T_new(const Tensor *a) {
    Tensor *out = tensor_zeros(a->cols, a->rows);
    tensor_T(a, out);
    return out;
}

void tensor_print(const char *label, const Tensor *t) {
    printf("[%s]  (%zu × %zu)\n", label, t->rows, t->cols);
    for (size_t i = 0; i < t->rows; i++) {
        printf("  [");
        for (size_t j = 0; j < t->cols; j++)
            printf(" %9.5f", tensor_get(t, i, j));
        printf(" ]\n");
    }
}