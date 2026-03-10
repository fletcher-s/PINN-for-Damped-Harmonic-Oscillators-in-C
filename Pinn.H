#ifndef PINN_H
#define PINN_H

#include "nn.h"

/*   Damped Harmonic Oscillator

     x''(t) + 2ζω₀ x'(t) + ω₀² x(t) = 0 */
typedef struct {
    double omega0;  /* natural frequency  ω₀          */
    double zeta;    /* damping ratio       ζ  (0<ζ<1)  */
    double x0;      /* initial position   x(0)         */
    double v0;      /* initial velocity   x'(0)        */
} DHOParams;

/* Derivative from finite differences */

/* Evaluate  x_net(t+h), x_net(t), x_net(t-h)  for a column vector of t's.
   Returns residual tensor shape (N × 1). */
Tensor *pinn_residual(Network *net, const Tensor *t_col,
                      double h, const DHOParams *p);

/* Initial-condition loss:
     L_ic = (x(0) - x0)^2 + (x'(0) - v0)^2          */
double pinn_ic_loss(Network *net, const DHOParams *p, double h);

/* MSE data loss  */
double pinn_data_loss(Network *net,
                      const Tensor *t_data,
                      const Tensor *x_data);

/* Exact analytical solution (under-damped case, ζ<1) */
double dho_exact(double t, const DHOParams *p);

/* 
   Training helpers
   */

typedef struct {
    double lr;           /* learning rate                        */
    int    epochs;       /* total optimisation steps             */
    int    n_colloc;     /* number of collocation points         */
    double t_start;
    double t_end;
    double fd_h;         /* finite-difference step size          */
    double w_res;        /* weight for residual loss             */
    double w_ic;         /* weight for IC loss                   */
    int    print_every;
} TrainConfig;

void pinn_train(Network *net, const DHOParams *p, const TrainConfig *cfg);

#endif /* PINN_H */