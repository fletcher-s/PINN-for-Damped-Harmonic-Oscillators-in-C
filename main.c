#include <stdio.h>
#include <math.h>
#include "pinn.h"

int main(void) {

    /*  Damped Harmonic Oscillator parameters  */
    DHOParams dho = {
        .omega0 = 2.0 * M_PI,
        .zeta   = 0.1,
        .x0     = 1.0,
        .v0     = 0.0
    };

    int            sizes[5] = {1, 32, 32, 32, 1};
    ActivationType acts[4]  = {ACT_TANH, ACT_TANH, ACT_TANH, ACT_LINEAR};
    Network *net = network_alloc(4, sizes, acts);

    TrainConfig cfg = {
        .lr          = 1e-3,
        .epochs      = 20000,
        .n_colloc    = 100,
        .t_start     = 0.0,
        .t_end       = 5.0,
        .fd_h        = 1e-4,
        .w_res       = 1.0,
        .w_ic        = 10.0,
        .print_every = 2000
    };

    printf("=== PINN: Damped Harmonic Oscillator ===\n");
    printf("  omega0 = %.4f rad/s,  zeta = %.4f\n", dho.omega0, dho.zeta);
    printf("  x(0)=%.2f,  v(0)=%.2f\n\n", dho.x0, dho.v0);

    pinn_train(net, &dho, &cfg);

    /* Evaluation and CSV export  */
    printf("\n%-10s  %-14s  %-14s  %-10s\n", "t", "PINN", "Exact", "|Error|");
    printf("%-10s  %-14s  %-14s  %-10s\n",
           "----------","----------","----------","----------");

    FILE *csv = fopen("results.csv", "w");
    if (csv) fprintf(csv, "t,pinn,exact,error\n");

    int    n_eval  = 200;
    double dt      = cfg.t_end / (n_eval - 1);
    double max_err = 0.0;

    for (int i = 0; i < n_eval; i++) {
        double tval = i * dt;
        Tensor *t_in   = tensor_zeros(1, 1);
        t_in->data[0]  = tval;

        Tensor *pred   = network_forward(net, t_in);
        double x_pred  = pred->data[0];
        double x_exact = dho_exact(tval, &dho);
        double err     = fabs(x_pred - x_exact);
        if (err > max_err) max_err = err;

        if (i % 10 == 0)
            printf("%-10.4f  %-14.6f  %-14.6f  %-10.2e\n",
                   tval, x_pred, x_exact, err);

        if (csv) fprintf(csv, "%.6f,%.8f,%.8f,%.8f\n",
                         tval, x_pred, x_exact, err);

        tensor_free(t_in);
        tensor_free(pred);
    }

    if (csv) { fclose(csv); printf("\nResults written to results.csv\n"); }
    printf("Max absolute error over [0, %.1f]: %.4e\n", cfg.t_end, max_err);
    printf("Run  'python plot.py'  to see the graph.\n");

    network_free(net);
    return 0;
}