#include "nn.h"
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include <stdio.h>

/* Activations */

static double tanh_d (double x) { double t = tanh(x); return 1.0 - t*t; }
static double sig    (double x) { return 1.0 / (1.0 + exp(-x)); }
static double sig_d  (double x) { double s = sig(x); return s * (1.0 - s); }
static double relu   (double x) { return x > 0.0 ? x : 0.0; }
static double relu_d (double x) { return x > 0.0 ? 1.0 : 0.0; }

void activation_forward(ActivationType act, const Tensor *in, Tensor *out) {
    size_t n = in->rows * in->cols;
    for (size_t i = 0; i < n; i++) {
        double v = in->data[i];
        switch (act) {
            case ACT_TANH:    out->data[i] = tanh(v);  break;
            case ACT_SIGMOID: out->data[i] = sig(v);   break;
            case ACT_RELU:    out->data[i] = relu(v);  break;
            case ACT_LINEAR:  out->data[i] = v;        break;
        }
    }
    out->rows = in->rows; out->cols = in->cols;
}

void activation_backward(ActivationType act, const Tensor *in, Tensor *out) {
    size_t n = in->rows * in->cols;
    for (size_t i = 0; i < n; i++) {
        double v = in->data[i];
        switch (act) {
            case ACT_TANH:    out->data[i] = tanh_d(v); break;
            case ACT_SIGMOID: out->data[i] = sig_d(v);  break;
            case ACT_RELU:    out->data[i] = relu_d(v); break;
            case ACT_LINEAR:  out->data[i] = 1.0;       break;
        }
    }
    out->rows = in->rows; out->cols = in->cols;
}

/*  Layer */

Layer *layer_alloc(int in_size, int out_size, ActivationType act) {
    Layer *l   = malloc(sizeof(Layer));
    l->in_size  = in_size;
    l->out_size = out_size;
    l->act      = act;

    /* Xavier initialisation: scale = sqrt(2 / (fan_in + fan_out)) */
    double scale = sqrt(2.0 / (in_size + out_size));
    l->W  = tensor_rand (in_size, out_size, scale);
    l->b  = tensor_zeros(1,       out_size);
    l->dW = tensor_zeros(in_size, out_size);
    l->db = tensor_zeros(1,       out_size);

    l->mW = tensor_zeros(in_size, out_size);
    l->vW = tensor_zeros(in_size, out_size);
    l->mb = tensor_zeros(1, out_size);
    l->vb = tensor_zeros(1, out_size);
    l->adam_t = 0;

    /* Caches filled during forward */
    l->x_cache = NULL;
    l->z_cache = NULL;
    l->a_cache = NULL;
    return l;
}

void layer_free(Layer *l) {
    if (!l) return;
    tensor_free(l->W);  tensor_free(l->b);
    tensor_free(l->dW); tensor_free(l->db);
    tensor_free(l->mW); tensor_free(l->vW);
    tensor_free(l->mb); tensor_free(l->vb);
    tensor_free(l->x_cache);
    tensor_free(l->z_cache);
    tensor_free(l->a_cache);
    free(l);
}

/* Forward: z = x @ W + b,  a = act(z)
   x shape: (batch × in_size)
   Returns: a  (batch × out_size)                */
Tensor *layer_forward(Layer *l, const Tensor *x) {
    int batch = (int)x->rows;

    /* Cache input */
    tensor_free(l->x_cache);
    l->x_cache = tensor_copy(x);

    /* z = x @ W  →  (batch × out_size) */
    tensor_free(l->z_cache);
    l->z_cache = tensor_zeros(batch, l->out_size);
    tensor_matmul(x, l->W, l->z_cache);

    /* z += b  (broadcast bias over batch) */
    for (int i = 0; i < batch; i++)
        for (int j = 0; j < l->out_size; j++)
            l->z_cache->data[i * l->out_size + j] += l->b->data[j];

    /* a = act(z) */
    tensor_free(l->a_cache);
    l->a_cache = tensor_zeros(batch, l->out_size);
    activation_forward(l->act, l->z_cache, l->a_cache);

    return tensor_copy(l->a_cache);  /* caller owns this copy */
}

/* Backward:
   dA_in : dL/da  (batch × out_size)

   Chain rule:
     dZ  = dA_in * act'(z)          element-wise
     dW += x^T @ dZ
     db += sum(dZ, axis=0)
     dX  = dZ @ W^T                 → returned to previous layer
*/
Tensor *layer_backward(Layer *l, const Tensor *dA_in) {
    int batch     = (int)l->x_cache->rows;

    /* dZ = dA_in * act'(z_cache) */
    Tensor *dact  = tensor_zeros(batch, l->out_size);
    activation_backward(l->act, l->z_cache, dact);
    Tensor *dZ    = tensor_zeros(batch, l->out_size);
    tensor_mul(dA_in, dact, dZ);
    tensor_free(dact);

    /* dW += x^T @ dZ  →  (in_size × out_size) */
    Tensor *xT    = tensor_T_new(l->x_cache);
    Tensor *dW_t  = tensor_matmul_new(xT, dZ);
    tensor_free(xT);
    for (size_t i = 0; i < (size_t)(l->in_size * l->out_size); i++)
        l->dW->data[i] += dW_t->data[i];
    tensor_free(dW_t);

    /* db += sum(dZ, axis=0)  →  (1 × out_size) */
    for (int j = 0; j < l->out_size; j++) {
        double s = 0.0;
        for (int i = 0; i < batch; i++)
            s += dZ->data[i * l->out_size + j];
        l->db->data[j] += s;
    }

    /* dX = dZ @ W^T  →  (batch × in_size) */
    Tensor *WT    = tensor_T_new(l->W);
    Tensor *dX    = tensor_matmul_new(dZ, WT);
    tensor_free(WT);
    tensor_free(dZ);
    return dX; 
}

void layer_update(Layer *l, double lr) {
    for (size_t i = 0; i < (size_t)(l->in_size * l->out_size); i++)
        l->W->data[i] -= lr * l->dW->data[i];
    for (int j = 0; j < l->out_size; j++)
        l->b->data[j] -= lr * l->db->data[j];
}

void layer_update_adam(Layer *l, double lr) {
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    l->adam_t++;
    double bc1 = 1.0 - pow(b1, l->adam_t);
    double bc2 = 1.0 - pow(b2, l->adam_t);

    for (size_t i = 0; i < (size_t)(l->in_size * l->out_size); i++) {
        double g = l->dW->data[i];
        l->mW->data[i] = b1 * l->mW->data[i] + (1.0-b1) * g;
        l->vW->data[i] = b2 * l->vW->data[i] + (1.0-b2) * g*g;
        double mhat = l->mW->data[i] / bc1;
        double vhat = l->vW->data[i] / bc2;
        l->W->data[i] -= lr * mhat / (sqrt(vhat) + eps);
    }
    for (int j = 0; j < l->out_size; j++) {
        double g = l->db->data[j];
        l->mb->data[j] = b1 * l->mb->data[j] + (1.0-b1) * g;
        l->vb->data[j] = b2 * l->vb->data[j] + (1.0-b2) * g*g;
        double mhat = l->mb->data[j] / bc1;
        double vhat = l->vb->data[j] / bc2;
        l->b->data[j] -= lr * mhat / (sqrt(vhat) + eps);
    }
}

void layer_zero_grad(Layer *l) {
    tensor_fill(l->dW, 0.0);
    tensor_fill(l->db, 0.0);
}

/*  Network */

Network *network_alloc(int n_layers, int *sizes, ActivationType *acts) {
    Network *net   = malloc(sizeof(Network));
    net->n_layers  = n_layers;
    net->layers    = malloc(n_layers * sizeof(Layer *));
    for (int i = 0; i < n_layers; i++)
        net->layers[i] = layer_alloc(sizes[i], sizes[i+1], acts[i]);
    return net;
}

void network_free(Network *net) {
    for (int i = 0; i < net->n_layers; i++) layer_free(net->layers[i]);
    free(net->layers);
    free(net);
}

Tensor *network_forward(Network *net, const Tensor *x) {
    Tensor *cur = tensor_copy(x);
    for (int i = 0; i < net->n_layers; i++) {
        Tensor *next = layer_forward(net->layers[i], cur);
        tensor_free(cur);
        cur = next;
    }
    return cur; 
}

void network_backward(Network *net, const Tensor *dL_out) {
    Tensor *grad = tensor_copy(dL_out);
    for (int i = net->n_layers - 1; i >= 0; i--) {
        Tensor *prev_grad = layer_backward(net->layers[i], grad);
        tensor_free(grad);
        grad = prev_grad;
    }
    tensor_free(grad);
}

void network_update(Network *net, double lr) {
    for (int i = 0; i < net->n_layers; i++) layer_update(net->layers[i], lr);
}

void network_update_adam(Network *net, double lr) {
    for (int i = 0; i < net->n_layers; i++) layer_update_adam(net->layers[i], lr);
}

void network_zero_grad(Network *net) {
    for (int i = 0; i < net->n_layers; i++) layer_zero_grad(net->layers[i]);
}