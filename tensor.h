#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>

/* Code for tensors */
typedef struct {
    double *data;
    size_t  rows;
    size_t  cols;
} Tensor;

/* Lifecycle */
Tensor *tensor_alloc(size_t rows, size_t cols);
Tensor *tensor_zeros(size_t rows, size_t cols);
Tensor *tensor_rand (size_t rows, size_t cols, double scale); /* Xavier-style */
Tensor *tensor_copy (const Tensor *src);
void    tensor_free (Tensor *t);

/* Element access */
static inline double tensor_get(const Tensor *t, size_t r, size_t c) {
    return t->data[r * t->cols + c];
}
static inline void tensor_set(Tensor *t, size_t r, size_t c, double v) {
    t->data[r * t->cols + c] = v;
}

/* Basic operations */
void tensor_add    (const Tensor *a, const Tensor *b, Tensor *out); /* out = a + b   */
void tensor_sub    (const Tensor *a, const Tensor *b, Tensor *out); /* out = a - b   */
void tensor_mul    (const Tensor *a, const Tensor *b, Tensor *out); /* out = a * b   (element-wise) */
void tensor_scale  (const Tensor *a, double s,        Tensor *out); /* out = s * a   */
void tensor_matmul (const Tensor *a, const Tensor *b, Tensor *out); /* out = a @ b   */
void tensor_T      (const Tensor *a,                  Tensor *out); /* out = a^T     */
void tensor_fill   (Tensor *t, double val);
void tensor_print  (const char *label, const Tensor *t);


Tensor *tensor_matmul_new(const Tensor *a, const Tensor *b);
Tensor *tensor_T_new     (const Tensor *a);

#endif /* TENSOR_H */