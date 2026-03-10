#ifndef NN_H
#define NN_H

#include "tensor.h"

/* Activation functions and their derivatives */
typedef enum { ACT_TANH, ACT_SIGMOID, ACT_RELU, ACT_LINEAR } ActivationType;

/* Apply activation element-wise: out[i] = act(in[i]) */
void activation_forward (ActivationType act, const Tensor *in, Tensor *out);

/* Apply activation derivative element-wise: out[i] = act'(in[i]) */
void activation_backward(ActivationType act, const Tensor *in, Tensor *out);

/* Single fully-connected layer
   
   Forward:  z = x @ W + b        (pre-activation)
             a = act(z)           (post-activation)
   Backward: propagate dL/da → dL/dx, accumulate dL/dW, dL/db */
typedef struct {
    int    in_size;
    int    out_size;
    ActivationType act;

    Tensor *W;       /* (in_size  × out_size) weights          */
    Tensor *b;       /* (1        × out_size) biases           */

    /* Cached forward values (needed for backward) */
    Tensor *x_cache; /* input  (batch × in_size)               */
    Tensor *z_cache; /* pre-activation (batch × out_size)      */
    Tensor *a_cache; /* post-activation (batch × out_size)     */

    /* Gradients (accumulate, then update) */
    Tensor *dW;
    Tensor *db;

    /* Adam moment estimates */
    Tensor *mW; Tensor *vW;
    Tensor *mb; Tensor *vb;
    int     adam_t;
} Layer;

Layer *layer_alloc (int in_size, int out_size, ActivationType act);
void   layer_free  (Layer *l);

/* Forward pass: returns post-activation output (new Tensor, caller frees) */
Tensor *layer_forward (Layer *l, const Tensor *x);

/* Backward pass:
   dA_in = gradient of loss w.r.t. THIS layer's output (batch × out_size)
   Returns gradient w.r.t. input x (batch × in_size) — caller frees      */
Tensor *layer_backward(Layer *l, const Tensor *dA_in);

/* Gradient-descent update: W -= lr*dW,  b -= lr*db */
void layer_update(Layer *l, double lr);

/* Adam update (beta1=0.9, beta2=0.999, eps=1e-8) */
void layer_update_adam(Layer *l, double lr);

/* Zero out accumulated gradients */
void layer_zero_grad(Layer *l);

/* Multi layer network */
typedef struct {
    int    n_layers;
    Layer **layers;
} Network;

Network *network_alloc(int n_layers, int *sizes, ActivationType *acts);
void     network_free (Network *net);

/* Full forward pass through all layers */
Tensor  *network_forward (Network *net, const Tensor *x);

/* Full backward pass; dL_out = dL/d(network output) */
void     network_backward(Network *net, const Tensor *dL_out);

/* Apply gradient update to every layer */
void     network_update  (Network *net, double lr);
void     network_update_adam(Network *net, double lr);
void     network_zero_grad(Network *net);

#endif /* NN_H */