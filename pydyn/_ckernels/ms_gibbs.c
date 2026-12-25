/* This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
 *
 * The loops of pydyn/ms_sbvar/_gibbs.py in C, which stays the definition: the same bits (tests/test_ms_sbvar.py).  They follow
 * contrib/ms-sbvar/TZcode/MatlabFiles/fn_gibbsrvar.m (Copyright (C) 1997-2012 Daniel Waggoner and Tao Zha) and the draws of
 * matlab/ms-sbvar/ms_mardd.m (Copyright (C) 2011-2026 Dynare Team) of Dynare 7.2, GPL-3.0-or-later.  Products are Octave's (sums in index
 * order from 0), factorisations those of the reference LAPACK handed in, A \ b is pydyn_oct_solve of octave_la.c.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void (*getrf_t)(const int *, const int *, double *, const int *, int *, int *);
typedef void (*geqrf_t)(const int *, const int *, double *, const int *, double *, double *, const int *, int *);
typedef void (*orgqr_t)(const int *, const int *, const int *, double *, const int *, const double *, double *, const int *, int *);

int pydyn_oct_solve(int n, int nrhs, const char *A, int64_t a0, int64_t a1, int trans, int typ, double *X, double *rc);
int pydyn_ola_idr(int n, const double *F, int want_inv, int shared_type, double *rc, double *det, double *iF);

/* Octave squares a 1 x 1 result with the C library's pow */
static double (*volatile lib_pow)(double, double) = pow;

/* y = A x (column-major, m x n) */
static void mv(int m, int n, const double *A, const double *x, double *y)
{
    for (int i = 0; i < m; i++) y[i] = 0.0;
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) y[i] += x[j] * A[i + (size_t)j * m];
}

static int solve(int n, int nrhs, const double *A, int trans, double *X)
{
    double rc[2];
    if (n == 1) { for (int j = 0; j < nrhs; j++) X[j] /= A[0]; return 0; }
    return pydyn_oct_solve(n, nrhs, (const char *)A, 8, 8 * (int64_t)n, trans, -1, X, rc) < 0;
}

/* iters Gibbs sweeps over the columns k .. n-1 of A0 (n x n, changed in place); after each of those from skip on, the log density of
 * column k at b goes to out.  q[i]: the free parameters of column i; UT[i] (n x q[i], one after the other in UT); Tinv: q[k] x q[k]; normals:
 * for every sweep and column q[i]-1 and fss+1 numbers; uniforms: one.  c: {const, log(2), lgamma, log(2 pi)}.
 * Returns the number of sweeps done: fewer than iters when a case came up that is left to the Python code (A0 is then that before the sweep). */
int64_t pydyn_ms_gibbs(int n, int k, int fss, const int *q, const double *UT, const double *Tinv, const double *b, double *A0, int64_t iters,
                       int64_t skip, const double *normals, const double *uniforms, double *out, const double *c, void *getrf, void *geqrf, void *orgqr)
{
    getrf_t r_getrf = (getrf_t)getrf;
    geqrf_t r_geqrf = (geqrf_t)geqrf;
    orgqr_t r_orgqr = (orgqr_t)orgqr;
    const int one = 1, qk = q[k];
    int info, lwork = 64 * n;
    size_t nn = (size_t)n * n;
    double *mem = (double *)malloc(sizeof(double) * (8 * nn + 72 * (size_t)n));
    int *ip = (int *)malloc(sizeof(int) * (size_t)n);
    if (!mem || !ip) { free(mem); free(ip); return 0; }
    double *X = mem, *W = X + nn, *Wk = W + nn, *V = Wk + nn, *R = V + nn, *F = R + nn, *old = F + nn, *w = old + nn, *w0 = w + n, *beta = w0 + n,
           *v = beta + n, *tau = v + n, *x = tau + n, *work = x + n;
    const double sd = sqrt(1.0 / (double)fss);
    int64_t it;
    for (it = 0; it < iters; it++) {
        memcpy(old, A0, sizeof(double) * nn);
        const double *U = UT;
        for (int i = 0; i < k; i++) U += (size_t)n * q[i];
        for (int i = k; i < n; i++) {
            const int qi = q[i];
            for (int r = 0; r < n; r++) for (int j = 0; j < n; j++) X[j + (size_t)r * n] = j == i ? 0.0 : A0[r + (size_t)j * n];
            r_getrf(&n, &n, X, &n, ip, &info);
            int j = 0;
            while (j < n && !(fabs(X[j + (size_t)j * n]) < DBL_EPSILON)) j++;
            if (j == n) goto leave;
            for (int r = 0; r < n; r++) w[r] = 0.0;
            w[j] = 1.0;
            for (int r = 0; r < j; r++) w[r] = X[r + (size_t)j * n];
            for (int r = j - 1; r >= 0; r--)                                /* dtrsm with -U */
                if (w[r] != 0.0) {
                    w[r] = w[r] / -X[r + (size_t)r * n];
                    for (int s = 0; s < r; s++) w[s] -= w[r] * -X[s + (size_t)r * n];
                }
            double s = 0.0;
            for (int l = 0; l < qi; l++) {
                double t = 0.0;
                for (int r = 0; r < n; r++) t += U[r + (size_t)l * n] * w[r];
                w0[l] = t;
                s += qi == 1 ? lib_pow(t, 2.0) : t * t;
            }
            s = sqrt(s);
            for (int l = 0; l < qi; l++) W[l] = w0[l] / s;
            r_geqrf(&qi, &one, W, &qi, tau, work, &lwork, &info);
            r_orgqr(&qi, &qi, &one, W, &qi, tau, work, &lwork, &info);
            for (int l = 1; l < qi; l++) beta[l] = sd * *normals++;
            double t = 0.0;
            for (int l = 0; l <= fss; l++) { double r = sd * *normals++; t += r * r; }
            beta[0] = *uniforms++ < 0.5 ? sqrt(t) : -sqrt(t);
            mv(qi, qi, W, beta, v);
            mv(n, qi, U, v, A0 + (size_t)i * n);
            if (i == k) memcpy(Wk, W, sizeof(double) * (size_t)qi * qi);
            U += (size_t)n * qi;
        }
        if (it < skip) continue;
        double rc, det;
        memcpy(V, Wk, sizeof(double) * (size_t)qk * qk);
        if (solve(qk, qk, Tinv, 0, V)) goto leave;
        memcpy(x, b, sizeof(double) * (size_t)qk);
        if (solve(qk, 1, V, 0, x)) goto leave;
        const double g1 = x[0];
        for (int r = 0; r < qk; r++) for (int j = 0; j < qk; j++) R[j + (size_t)r * qk] = F[(size_t)r * qk + j] = V[r + (size_t)j * qk];
        if (!pydyn_ola_idr(qk, F, 0, 0, &rc, &det, NULL)) goto leave;
        r_geqrf(&qk, &qk, R, &qk, tau, work, &lwork, &info);
        for (int j = 0; j < qk; j++) for (int r = j + 1; r < qk; r++) R[r + (size_t)j * qk] = 0.0;
        memcpy(x, b, sizeof(double) * (size_t)qk);
        if (solve(qk, 1, R, 1, x) || solve(qk, 1, R, 0, x)) goto leave;
        double t = 0.0;
        for (int r = 0; r < qk; r++) t += (0.5 * fss * b[r]) * x[r];
        *out++ = c[0] - log(fabs(det)) - 0.5 * (qk - 1) * c[3] - 0.5 * (fss + 1) * c[1] - c[2] + fss * log(fabs(g1)) - t;
    }
    free(mem);
    free(ip);
    return it;
leave:
    memcpy(A0, old, sizeof(double) * nn);
    free(mem);
    free(ip);
    return it;
}
