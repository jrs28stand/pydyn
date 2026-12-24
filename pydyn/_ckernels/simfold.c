/* This file is part of pydyn.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY
 * WARRANTY; see the GNU General Public License (file LICENSE) for details.
 *
 * Simulations at orders 2 and 3 where reflapack.regroup() allows another order of the same sums (pydyn/_simfold.py, the definition of
 * the layouts; the loops it replaces are in simulate.py): every product of two or three symmetric terms is formed once, and the rows
 * that are not states come from one matrix product per block of B periods.  All matrices column-major, numpy's ILP64 BLAS.  A period's
 * terms are one column of a Z matrix.  Paths (R of them) are independent. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void (*sf_gemm_t)(int, int, int, int64_t, int64_t, int64_t, double, const double *, int64_t, const double *, int64_t, double,
                          double *, int64_t);
typedef void (*sf_gemv_t)(int, int, int64_t, int64_t, double, const double *, int64_t, const double *, int64_t, double, double *, int64_t);
static sf_gemm_t sf_gemm;
static sf_gemv_t sf_gemv;

void pydyn_sim_set_blas(void *gemm, void *gemv)
{
    sf_gemm = (sf_gemm_t)gemm;
    sf_gemv = (sf_gemv_t)gemv;
}

/* C = A B + beta C;  A m x k, B k x n */
static void mm(int64_t m, int64_t n, int64_t k, const double *A, const double *B, double beta, double *C)
{
    if (k > 0) sf_gemm(102, 111, 111, m, n, k, 1.0, A, m, B, k, beta, C, m);
    else if (beta == 0.0) memset(C, 0, sizeof(double) * m * n);
}

static double *kron(double *z, int na, const double *a, int nb, const double *b)
{
    for (int i = 0; i < na; i++) {
        double v = a[i];
        for (int j = 0; j < nb; j++) *z++ = v * b[j];
    }
    return z;
}

static double *sym2(double *z, int n, const double *a)
{
    for (int i = 0; i < n; i++) {
        double v = a[i];
        for (int j = i; j < n; j++) *z++ = v * a[j];
    }
    return z;
}

static double *sym3(double *z, int n, const double *a)
{
    for (int i = 0; i < n; i++)
        for (int j = i; j < n; j++) {
            double v = a[i] * a[j];
            for (int k = j; k < n; k++) *z++ = v * a[k];
        }
    return z;
}

/* [sym3(x); sym3(u); kron(sym2(x), u); kron(x, sym2(u))] */
static double *cubic(double *z, int nx, const double *x, int ne, const double *u)
{
    double *p = sym3(sym3(z, nx, x), ne, u);
    for (int i = 0; i < nx; i++)
        for (int j = i; j < nx; j++) {
            double v = x[i] * x[j];
            for (int k = 0; k < ne; k++) *p++ = v * u[k];
        }
    for (int i = 0; i < nx; i++) {
        double v = x[i];
        for (int j = 0; j < ne; j++) {
            double w = v * u[j];
            for (int k = j; k < ne; k++) *p++ = w * u[k];
        }
    }
    return p;
}

/* number of those */
static int64_t ncubic(int64_t nx, int64_t ne)
{
    return nx * (nx + 1) / 2 * (nx + 2) / 3 + ne * (ne + 1) / 2 * (ne + 2) / 3 + nx * (nx + 1) / 2 * ne + nx * (ne * (ne + 1) / 2);
}

/* X[:, t] = x; x = hx x + C[ipred, t]  (C: N x b) */
static void recursion(int nx, int N, int b, const double *hx, const double *C, const int64_t *ipred, double *x, double *X, double *tmp)
{
    for (int t = 0; t < b; t++) {
        memcpy(X + (int64_t)t * nx, x, sizeof(double) * nx);
        for (int i = 0; i < nx; i++) tmp[i] = C[(int64_t)t * N + ipred[i]];
        if (nx > 0) sf_gemv(102, 111, nx, nx, 1.0, hx, nx, x, 1, 1.0, tmp, 1);
        memcpy(x, tmp, sizeof(double) * nx);
    }
}

/* out[t, ov] = ys_ov + Y[:, t] */
static void put(int N, int b, const double *Y, const int64_t *ov, const double *ys_ov, double *out)
{
    for (int t = 0; t < b; t++)
        for (int i = 0; i < N; i++) out[(int64_t)t * N + ov[i]] = ys_ov[i] + Y[(int64_t)t * N + i];
}

/* Orders 2 and 3 without pruning: y = cst + G z, z = [x; u; sym2(x); sym2(u); kron(x, u)] and at order 3 (third) the cubic terms of
 * cubic(), x the states of y.  Gs: the state rows of G,
 * cs: those of cst.  shocks R x T x ne (row-major), x0 R x nx, out R x T x N. */
int pydyn_sim_full(int third, int R, int T, int N, int nx, int ne, int B, const double *G, const double *Gs, const double *cst, const double *cs,
                    const double *ys_ov, const int64_t *ov, const int64_t *ipred, const double *shocks, const double *x0, double *out)
{
    int64_t nz = nx + ne + (int64_t)nx * (nx + 1) / 2 + (int64_t)ne * (ne + 1) / 2 + (int64_t)nx * ne;
    if (third) nz += ncubic(nx, ne);
    double *Z = (double *)malloc(sizeof(double) * (nz * B + (int64_t)N * B + 2 * nx + 1));
    if (!Z) return 0;
    double *Y = Z + nz * B, *x = Y + (int64_t)N * B, *nxt = x + nx;
    for (int r = 0; r < R; r++) {
        memcpy(x, x0 + (int64_t)r * nx, sizeof(double) * nx);
        for (int lo = 0; lo < T; lo += B) {
            int b = T - lo < B ? T - lo : B;
            for (int t = 0; t < b; t++) {
                const double *u = shocks + ((int64_t)r * T + lo + t) * ne;
                double *z = Z + t * nz, *p = z;
                memcpy(p, x, sizeof(double) * nx);
                memcpy(p + nx, u, sizeof(double) * ne);
                p = sym2(sym2(p + nx + ne, nx, x), ne, u);
                p = kron(p, nx, x, ne, u);
                if (third) cubic(p, nx, x, ne, u);
                if (nx > 0) {
                    memcpy(nxt, cs, sizeof(double) * nx);
                    sf_gemv(102, 111, nx, nz, 1.0, Gs, nx, z, 1, 1.0, nxt, 1);
                    memcpy(x, nxt, sizeof(double) * nx);
                }
            }
            for (int t = 0; t < b; t++) memcpy(Y + (int64_t)t * N, cst, sizeof(double) * N);
            mm(N, b, nz, G, Z, 1.0, Y);
            put(N, b, Y, ov, ys_ov, out + ((int64_t)r * T + lo) * N);
        }
    }
    free(Z);
    return 1;
}

/* Pruned orders 2 and 3.  x1 = hx x1 + hu u.  C2 = G2 z2 + cst, z2 = [sym2(x1); sym2(u); kron(x1, u)].  At order 3 (G3 != NULL)
 * x2 = hx x2 + C2[ipred], C3 = G3 z3, z3 = [kron(x1, x2); kron(x2, u); sym3(x1); sym3(u); kron(sym2(x1), u); kron(x1, sym2(u)); x1; u],
 * x3 = hx x3 + C3[ipred] and y = ghx (x1 + x2 + x3) + ghu u + C2 + C3.  At order 2 the states of the whole rule follow one recursion,
 * x = hx x + (ghu u + C2)[ipred], and y = ghx x + ghu u + C2. */
int pydyn_sim_pruned(int R, int T, int N, int nx, int ne, int B, const double *ghx, const double *ghu, const double *hx, const double *hu,
                     const double *G2, const double *G3, const double *cst, const double *ys_ov, const int64_t *ov,
                     const int64_t *ipred, const double *shocks, const double *x0, double *out)
{
    int third = G3 != NULL;
    int64_t n2 = (int64_t)nx * (nx + 1) / 2, q2 = (int64_t)ne * (ne + 1) / 2, nxu = (int64_t)nx * ne;
    int64_t nz2 = n2 + q2 + nxu, nz3 = 0;
    if (third)
        nz3 = (int64_t)nx * nx + nxu + ncubic(nx, ne) + nx + ne;
    int64_t nz = nz3 > nz2 ? nz3 : nz2;
    int64_t size = nz * B + (int64_t)ne * B + 3 * (int64_t)N * B + 4 * (int64_t)nx * B + 5 * (int64_t)nx + 1;
    double *buf = (double *)malloc(sizeof(double) * size);
    if (!buf) return 0;
    double *Z = buf, *U = Z + nz * B, *C = U + (int64_t)ne * B, *Y = C + (int64_t)N * B, *C3 = Y + (int64_t)N * B;
    double *X1 = C3 + (int64_t)N * B, *X2 = X1 + (int64_t)nx * B, *X = X2 + (int64_t)nx * B, *X3 = X + (int64_t)nx * B;
    double *x1 = X3 + (int64_t)nx * B, *x2 = x1 + nx, *x = x2 + nx, *x3 = x + nx, *tmp = x3 + nx;
    for (int r = 0; r < R; r++) {
        memcpy(x1, x0 + (int64_t)r * nx, sizeof(double) * nx);
        memcpy(x, x1, sizeof(double) * nx);
        memset(x2, 0, sizeof(double) * nx);
        memset(x3, 0, sizeof(double) * nx);
        for (int lo = 0; lo < T; lo += B) {
            int b = T - lo < B ? T - lo : B;
            memcpy(U, shocks + ((int64_t)r * T + lo) * ne, sizeof(double) * ne * b);
            for (int t = 0; t < b; t++) {                 /* first order: its own linear recursion */
                memcpy(X1 + (int64_t)t * nx, x1, sizeof(double) * nx);
                if (nx > 0) {
                    memset(tmp, 0, sizeof(double) * nx);
                    sf_gemv(102, 111, nx, nx, 1.0, hx, nx, x1, 1, 1.0, tmp, 1);
                    if (ne > 0) sf_gemv(102, 111, nx, ne, 1.0, hu, nx, U + (int64_t)t * ne, 1, 1.0, tmp, 1);
                    memcpy(x1, tmp, sizeof(double) * nx);
                }
            }
            for (int t = 0; t < b; t++) {
                const double *a = X1 + (int64_t)t * nx, *u = U + (int64_t)t * ne;
                kron(sym2(sym2(Z + t * nz2, nx, a), ne, u), nx, a, ne, u);
            }
            for (int t = 0; t < b; t++) memcpy(C + (int64_t)t * N, cst, sizeof(double) * N);
            mm(N, b, nz2, G2, Z, 1.0, C);
            if (!third) {
                mm(N, b, ne, ghu, U, 1.0, C);                                   /* C = ghu u + C2 */
                recursion(nx, N, b, hx, C, ipred, x, X, tmp);
                memcpy(Y, C, sizeof(double) * (int64_t)N * b);
                mm(N, b, nx, ghx, X, 1.0, Y);
            } else {
                mm(N, b, ne, ghu, U, 0.0, Y);
                for (int64_t i = 0; i < (int64_t)N * b; i++) Y[i] += C[i];       /* ghu u + C2 */
                recursion(nx, N, b, hx, C, ipred, x2, X2, tmp);
                for (int t = 0; t < b; t++) {
                    const double *a = X1 + (int64_t)t * nx, *a2 = X2 + (int64_t)t * nx, *u = U + (int64_t)t * ne;
                    double *p = Z + t * nz3;
                    p = kron(kron(p, nx, a, nx, a2), nx, a2, ne, u);
                    double *s4 = cubic(p, nx, a, ne, u);
                    memcpy(s4, a, sizeof(double) * nx);
                    memcpy(s4 + nx, u, sizeof(double) * ne);
                }
                mm(N, b, nz3, G3, Z, 0.0, C3);
                recursion(nx, N, b, hx, C3, ipred, x3, X3, tmp);
                for (int64_t i = 0; i < (int64_t)nx * b; i++) X[i] = X1[i] + X2[i] + X3[i];
                for (int64_t i = 0; i < (int64_t)N * b; i++) Y[i] += C3[i];
                mm(N, b, nx, ghx, X, 1.0, Y);
            }
            put(N, b, Y, ov, ys_ov, out + ((int64_t)r * T + lo) * N);
        }
    }
    free(buf);
    return 1;
}
