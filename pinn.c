#include "pinn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exact solution */
double dho_exact(double t, const DHOParams *p) {
    double wd  = p->omega0 * sqrt(1.0 - p->zeta * p->zeta);
    double env = exp(-p->zeta * p->omega0 * t);
    double A   = p->x0;
    double B   = (p->v0 + p->zeta * p->omega0 * p->x0) / wd;
    return env * (A * cos(wd * t) + B * sin(wd * t));
}

/* Residual (for evaluation / external use) */
Tensor *pinn_residual(Network *net, const Tensor *t_col,
                      double h, const DHOParams *p) {
    int N = (int)t_col->rows;
    Tensor *t_p = tensor_copy(t_col);
    Tensor *t_m = tensor_copy(t_col);
    for (int i = 0; i < N; i++) { t_p->data[i] += h; t_m->data[i] -= h; }

    Tensor *xp = network_forward(net, t_p);
    Tensor *x0 = network_forward(net, t_col);
    Tensor *xm = network_forward(net, t_m);

    double h2 = h*h, c1 = 2.0*p->zeta*p->omega0, w2 = p->omega0*p->omega0;
    Tensor *res = tensor_zeros(N, 1);
    for (int i = 0; i < N; i++) {
        double xdot  = (xp->data[i] - xm->data[i]) / (2.0*h);
        double xddot = (xp->data[i] - 2.0*x0->data[i] + xm->data[i]) / h2;
        res->data[i] = xddot + c1*xdot + w2*x0->data[i];
    }
    tensor_free(t_p); tensor_free(t_m);
    tensor_free(xp);  tensor_free(x0);  tensor_free(xm);
    return res;
}

double pinn_ic_loss(Network *net, const DHOParams *p, double h) {
    Tensor *t0  = tensor_zeros(1,1);
    Tensor *th  = tensor_zeros(1,1); th->data[0] = h;
    Tensor *x0  = network_forward(net, t0);
    Tensor *xh  = network_forward(net, th);
    double x0p  = x0->data[0];
    double v0p  = (xh->data[0] - x0p) / h;
    double L    = (x0p-p->x0)*(x0p-p->x0) + (v0p-p->v0)*(v0p-p->v0);
    tensor_free(t0); tensor_free(th); tensor_free(x0); tensor_free(xh);
    return L;
}

double pinn_data_loss(Network *net, const Tensor *t_data, const Tensor *x_data) {
    int N = (int)t_data->rows;
    Tensor *xp = network_forward(net, t_data);
    double mse = 0.0;
    for (int i = 0; i < N; i++) { double d = xp->data[i]-x_data->data[i]; mse+=d*d; }
    tensor_free(xp);
    return mse/N;
}

/* Gradient clipping (by global norm) */
static void clip_grad_norm(Network *net, double max_norm) {
    double norm2 = 0.0;
    for (int l = 0; l < net->n_layers; l++) {
        Layer *ly = net->layers[l];
        for (size_t i = 0; i < (size_t)(ly->in_size * ly->out_size); i++)
            norm2 += ly->dW->data[i] * ly->dW->data[i];
        for (int j = 0; j < ly->out_size; j++)
            norm2 += ly->db->data[j] * ly->db->data[j];
    }
    double norm = sqrt(norm2);
    if (norm > max_norm) {
        double scale = max_norm / norm;
        for (int l = 0; l < net->n_layers; l++) {
            Layer *ly = net->layers[l];
            for (size_t i = 0; i < (size_t)(ly->in_size * ly->out_size); i++)
                ly->dW->data[i] *= scale;
            for (int j = 0; j < ly->out_size; j++)
                ly->db->data[j] *= scale;
        }
    }
}

/* Training loop */
void pinn_train(Network *net, const DHOParams *p, const TrainConfig *cfg) {
    int    N  = cfg->n_colloc;
    double dt = (cfg->t_end - cfg->t_start) / (N - 1);
    double h  = cfg->fd_h;
    double h2 = h*h;
    double c1 = 2.0*p->zeta*p->omega0;
    double w2 = p->omega0*p->omega0;

    /* Collocation grids */
    Tensor *t_col = tensor_zeros(N, 1);
    Tensor *t_p   = tensor_zeros(N, 1);
    Tensor *t_m   = tensor_zeros(N, 1);
    for (int i = 0; i < N; i++) {
        t_col->data[i] = cfg->t_start + i * dt;
        t_p->data[i]   = t_col->data[i] + h;
        t_m->data[i]   = t_col->data[i] - h;
    }

    /* IC tensors */
    Tensor *t_ic = tensor_zeros(1,1);
    Tensor *t_ih = tensor_zeros(1,1); t_ih->data[0] = h;

    /* dr/dx coefficients */
    double ap = 1.0/h2 + c1/(2.0*h);
    double a0 = -2.0/h2 + w2;
    double am = 1.0/h2 - c1/(2.0*h);

    for (int epoch = 0; epoch < cfg->epochs; epoch++) {

        network_zero_grad(net);

        /* Forward passes */
        Tensor *xp  = network_forward(net, t_p);
        Tensor *x0  = network_forward(net, t_col);
        Tensor *xm  = network_forward(net, t_m);

        /* Residuals */
        Tensor *g_p = tensor_zeros(N, 1);
        Tensor *g_0 = tensor_zeros(N, 1);
        Tensor *g_m = tensor_zeros(N, 1);
        double  L_res = 0.0;

        for (int i = 0; i < N; i++) {
            double ri = ap*xp->data[i] + a0*x0->data[i] + am*xm->data[i];
            L_res += ri * ri;
            double dLdri = cfg->w_res * 2.0 * ri / N;
            g_p->data[i] = dLdri * ap;
            g_0->data[i] = dLdri * a0;
            g_m->data[i] = dLdri * am;
        }
        L_res *= cfg->w_res / N;
        tensor_free(xp); tensor_free(x0); tensor_free(xm);

        /* Backprop: must redo forward to restore caches */
        Tensor *tmp;
        tmp = network_forward(net, t_p);   tensor_free(tmp);
        network_backward(net, g_p);

        tmp = network_forward(net, t_col); tensor_free(tmp);
        network_backward(net, g_0);

        tmp = network_forward(net, t_m);   tensor_free(tmp);
        network_backward(net, g_m);

        tensor_free(g_p); tensor_free(g_0); tensor_free(g_m);

        /* IC loss  */
        Tensor *xic = network_forward(net, t_ic);
        Tensor *xih = network_forward(net, t_ih);
        double  x0p = xic->data[0];
        double  v0p = (xih->data[0] - x0p) / h;
        double  L_ic = cfg->w_ic * ((x0p-p->x0)*(x0p-p->x0)
                                   +(v0p-p->v0)*(v0p-p->v0));
        tensor_free(xic); tensor_free(xih);

        double dx_ic = cfg->w_ic*2.0*(x0p-p->x0) + cfg->w_ic*2.0*(v0p-p->v0)*(-1.0/h);
        double dx_ih = cfg->w_ic*2.0*(v0p-p->v0)*(1.0/h);

        Tensor *g_ic = tensor_zeros(1,1); g_ic->data[0] = dx_ic;
        Tensor *g_ih = tensor_zeros(1,1); g_ih->data[0] = dx_ih;

        tmp = network_forward(net, t_ic); tensor_free(tmp);
        network_backward(net, g_ic);

        tmp = network_forward(net, t_ih); tensor_free(tmp);
        network_backward(net, g_ih);

        tensor_free(g_ic); tensor_free(g_ih);

        /* Clip & update */
        clip_grad_norm(net, 1.0);
        network_update_adam(net, cfg->lr);

        if (epoch % cfg->print_every == 0)
            printf("Epoch %5d | L_res = %.4e | L_ic = %.4e | Total = %.4e\n",
                   epoch, L_res, L_ic, L_res+L_ic);
    }

    tensor_free(t_col); tensor_free(t_p); tensor_free(t_m);
    tensor_free(t_ic);  tensor_free(t_ih);
}