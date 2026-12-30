/* This file is part of pydyn.
 *
 * Kernels of pydyn.heterogeneity: C versions of the Fortran MEX files of Dynare 7.2 for heterogeneous agents, mex/sources/heterogeneity/ *.f08
 * and utils/ *.f08 (Copyright (C) 2025-2026 Dynare Team; author Normann Rion) and mex/sources/block_trust_region/trust_region.f08
 * (Copyright (C) 2019-2026 Dynare Team), GPL-3.0-or-later, modified in 2026.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY
 * WARRANTY; see the GNU General Public License (file LICENSE) for details.
 *
 * Every sum is formed in the order of the Fortran code and of the reference BLAS it calls, without fused multiply-adds, so that the results
 * have the bits of the MEX files.  Arrays are column-major, indices of grid intervals 0-based.  The equations of the model come as
 * instruction tapes (pydyn/heterogeneity/tape.py). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32                                          /* no threads: every "creation" fails and the caller does the work */
typedef int pthread_t;
#define pthread_create(id, attr, f, arg) (1)
#define pthread_join(id, r) ((void)0)
#else
#include <pthread.h>
#endif

#define NMAX 6                                   /* individual states */

/* ------------------------------------------------------------------------------------------------ the equations */
enum { ADD, SUB, MUL, DIV, POW, NEG, EXP, LOG, LOG10, SQRT, ABS, SIGN, SIN, COS, TAN, ASIN, ACOS, ATAN, SINH, COSH, TANH, ASINH, ACOSH, ATANH,
       MAX, MIN, ERF, ERFC, LT, LE, GT, GE, EQ, NE, CBRT, GAMMA_, POWD, PDF };

/* getPowerDeriv.m */
static double power_deriv(double x, double p, int k)
{
    if (fabs(x) < 1e-12 && p >= 0 && k > p && fabs(p - round(p)) < 1e-12) return 0.0;
    double d = pow(x, p - k);
    for (int i = 0; i < k; i++) { d = d * p; p = p - 1; }
    return d;
}

static void run(int n, const int *q, double *r)
{
    for (const int *e = q + 4 * (size_t)n; q < e; q += 4) {
        const double a = r[q[2]], b = r[q[3]];
        double v;
        switch (q[0]) {
        case ADD: v = a + b; break;
        case SUB: v = a - b; break;
        case MUL: v = a * b; break;
        case DIV: v = a / b; break;
        case POW: v = pow(a, b); break;
        case NEG: v = -a; break;
        case EXP: v = exp(a); break;
        case LOG: v = log(a); break;
        case LOG10: v = log10(a); break;
        case SQRT: v = sqrt(a); break;
        case ABS: v = fabs(a); break;
        case SIGN: v = (a > 0) - (a < 0); if (a != a) v = a; break;
        case SIN: v = sin(a); break;
        case COS: v = cos(a); break;
        case TAN: v = tan(a); break;
        case ASIN: v = asin(a); break;
        case ACOS: v = acos(a); break;
        case ATAN: v = atan(a); break;
        case SINH: v = sinh(a); break;
        case COSH: v = cosh(a); break;
        case TANH: v = tanh(a); break;
        case ASINH: v = asinh(a); break;
        case ACOSH: v = acosh(a); break;
        case ATANH: v = atanh(a); break;
        case MAX: v = fmax(a, b); break;
        case MIN: v = fmin(a, b); break;
        case ERF: v = erf(a); break;
        case ERFC: v = erfc(a); break;
        case LT: v = a < b; break;
        case LE: v = a <= b; break;
        case GT: v = a > b; break;
        case GE: v = a >= b; break;
        case EQ: v = a == b; break;
        case NE: v = a != b; break;
        case CBRT: v = cbrt(a); break;
        case PDF: v = exp(-(a * a) / 2) / 2.5066282746310002; break;
        case POWD: v = power_deriv(a, r[q[3]], (int)r[q[3] + 1]); break;      /* the order of the derivative stands after the exponent */
        default: v = NAN;
        }
        r[q[1]] = v;
    }
}

/* npts points: the inputs in[k + nin*p] go to the registers rin[k], the outputs of the registers rout[k] to out[k + nout*p] */
void pydyn_hk_eval(int n, const int *q, double *r, int64_t npts, int nin, const int *rin, const double *in, int nout, const int *rout, double *out)
{
    for (int64_t p = 0; p < npts; p++) {
        for (int k = 0; k < nin; k++) r[rin[k]] = in[k + nin * p];
        run(n, q, r);
        for (int k = 0; k < nout; k++) out[k + nout * p] = r[rout[k]];
    }
}

/* exp of n numbers as gfortran compiles a loop: pairs through libmvec's _ZGVbN2v_exp (f), the last one of an odd number through exp */
typedef double v2 __attribute__((vector_size(16)));
void pydyn_hk_vexp(void *f, int n, double *x)
{
    int i = 0;
#ifdef __SSE2__
    v2 (*g)(v2) = (v2 (*)(v2))f;
    if (g) for (; i + 1 < n; i += 2) { v2 v; memcpy(&v, x + i, 16); v = g(v); memcpy(x + i, &v, 16); }
#else
    (void)f;
#endif
    for (; i < n; i++) x[i] = exp(x[i]);
}

/* ------------------------------------------------------------------------------------------------ interpolation */
/* interpolation.f08, bracket_linear_weight: the interval of each query point and the weight of its lower end */
static inline void bracket1(int n, const double *x, double q, int *ind, double *w)
{
    if (q < x[0]) { *ind = 0; *w = 1.0; }
    else if (q >= x[n - 1]) { *ind = n - 2; *w = 0.0; }
    else {
        int lo = 0, hi = n - 1;
        while (hi - lo > 1) {
            int mid = (hi + lo + 2) / 2 - 1;                                  /* the 1-based midpoint of the Fortran code */
            if (q >= x[mid]) lo = mid; else hi = mid;
        }
        *ind = lo;
        *w = (x[lo + 1] - q) / (x[lo + 1] - x[lo]);
    }
}

void pydyn_hk_bracket(int n, const double *x, int64_t nq, const double *xq, int *ind, double *w)
{
    for (int64_t i = 0; i < nq; i++) bracket1(n, x, xq[i], ind + i, w + i);
}

static int flip_of(int t) { int k = 0; while (!(t & 1)) { t >>= 1; k++; } return k; }        /* gray_code.f08: the dimension that flips at step t >= 1 */

/* gray_code.f08: the corners of the cells of N points in n dimensions, in the order of the Gray code; idx[t*N + j] the linear index of the corner
 * (-1 where it has no weight), beta[t*N + j] its weight, from the weights ind, w (N x n) of the lower ends */
void pydyn_hk_corners(int64_t N, int n, const int *ind, const double *w, const int *dims, int *idx, double *beta)
{
    int K = 1 << n, stride[NMAX], up[NMAX] = {0};
    stride[0] = 1;
    for (int k = 1; k < n; k++) stride[k] = stride[k - 1] * dims[k - 1];
    int *lin = (int *)malloc(sizeof(int) * (size_t)N), *z = (int *)malloc(sizeof(int) * (size_t)N);
    double *b = (double *)malloc(sizeof(double) * (size_t)N);
    for (int64_t j = 0; j < N; j++) {
        int a = 0, h = 0;
        double p = 1.0;
        for (int k = 0; k < n; k++) {
            double v = w[j + N * k];
            a += stride[k] * ind[j + N * k];
            if (v == 0.0) h++; else p = p * v;
        }
        lin[j] = a; z[j] = h; b[j] = p;
        idx[j] = h == 0 ? a : -1;
        beta[j] = p;
    }
    for (int t = 1; t < K; t++) {
        int k = flip_of(t), s = up[k] ? -stride[k] : stride[k];
        up[k] = !up[k];
        for (int64_t j = 0; j < N; j++) {
            double v = w[j + N * k];
            lin[j] += s;
            if (v == 1.0) z[j] += up[k] ? 1 : -1;
            else if (v == 0.0) z[j] += up[k] ? -1 : 1;
            else b[j] = b[j] * (up[k] ? (1.0 - v) / v : v / (1.0 - v));
            idx[t * N + j] = z[j] == 0 ? lin[j] : -1;
            beta[t * N + j] = b[j];
        }
    }
    free(lin); free(z); free(b);
}

/* compute_Phi_tilde_e.f08 and sparse(): the expectation of the policies at the next state as a matrix (N_sp x N_sp) in compressed columns with
 * ascending rows; returns the number of elements.  colptr: N_sp + 1; rows, vals: at most 2^n * N_e * N_sp */
int64_t pydyn_hk_phi_e(int64_t Nsp, int n, const int *ind, const double *w, const int *dims, int Ne, const double *Mu, int64_t *colptr, int *rows, double *vals)
{
    int K = 1 << n, stride[NMAX];
    stride[0] = 1;
    for (int k = 1; k < n; k++) stride[k] = stride[k - 1] * dims[k - 1];
    int64_t nz = 0;
    double *v = (double *)malloc(sizeof(double) * (size_t)Ne * K);
    colptr[0] = 0;
    for (int64_t j = 0; j < Nsp; j++) {
        int e = (int)(j % Ne), a = 0, z = 0, up[NMAX] = {0}, pos[1 << NMAX], nc = 0, order[1 << NMAX];
        double b = 1.0;
        for (int k = 0; k < n; k++) {
            double q = w[j + Nsp * k];
            a += stride[k] * ind[j + Nsp * k];
            if (q == 0.0) z++; else b = b * q;
        }
        double *c = v;
        for (int k = 0; k < Ne; k++) c[k] = b * Mu[e + Ne * k];
        double cur[256], *cu = Ne <= 256 ? cur : (double *)malloc(sizeof(double) * (size_t)Ne);
        memcpy(cu, c, sizeof(double) * (size_t)Ne);
        if (z == 0) pos[nc++] = a;
        for (int t = 1; t < K; t++) {
            int k = flip_of(t);
            double q = w[j + Nsp * k];
            a += up[k] ? -stride[k] : stride[k];
            up[k] = !up[k];
            if (q == 1.0) z += up[k] ? 1 : -1;
            else if (q == 0.0) z += up[k] ? -1 : 1;
            else { double r = up[k] ? (1.0 - q) / q : q / (1.0 - q); for (int m = 0; m < Ne; m++) cu[m] = cu[m] * r; }
            if (z == 0) { memcpy(v + (size_t)Ne * nc, cu, sizeof(double) * (size_t)Ne); pos[nc++] = a; }
        }
        if (cu != cur) free(cu);
        for (int i = 0; i < nc; i++) {
            int p = i;
            while (p > 0 && pos[order[p - 1]] > pos[i]) { order[p] = order[p - 1]; p--; }
            order[p] = i;
        }
        for (int i = 0; i < nc; i++)
            for (int k = 0; k < Ne; k++) {
                double q = v[(size_t)Ne * order[i] + k];
                if (q != 0.0) { rows[nz] = pos[order[i]] * Ne + k; vals[nz++] = q; }
            }
        colptr[j + 1] = nz;
    }
    free(v);
    return nz;
}

/* X * S for a dense X (m x nr) and a sparse S (nr x nc, compressed columns): Octave's loop */
void pydyn_hk_csc_apply(int m, int64_t nc, const int64_t *cp, const int *ri, const double *va, const double *X, double *Y)
{
    for (int64_t j = 0; j < nc; j++) {
        double *y = Y + m * j;
        for (int i = 0; i < m; i++) y[i] = 0.0;
        for (int64_t p = cp[j]; p < cp[j + 1]; p++) {
            const double v = va[p], *x = X + (size_t)m * ri[p];
            for (int i = 0; i < m; i++) y[i] += x[i] * v;
        }
    }
}

/* C = A * B, A (m x k), B (k x n): reference dgemm('N','N') */
static void gemm_nn(int m, int n, int k, const double *A, const double *B, double *C)
{
    for (int j = 0; j < n; j++) {
        double *c = C + (size_t)m * j;
        for (int i = 0; i < m; i++) c[i] = 0.0;
        for (int l = 0; l < k; l++) {
            const double t = B[l + (size_t)k * j], *a = A + (size_t)m * l;
            for (int i = 0; i < m; i++) c[i] += t * a[i];
        }
    }
}

/* C = A * M', A (m x k), M (n x k): reference dgemm('N','T') */
static void gemm_nt(int m, int n, int k, const double *A, const double *M, double *C)
{
    for (int j = 0; j < n; j++) {
        double *c = C + (size_t)m * j;
        for (int i = 0; i < m; i++) c[i] = 0.0;
        for (int l = 0; l < k; l++) {
            const double t = M[j + (size_t)n * l], *a = A + (size_t)m * l;
            for (int i = 0; i < m; i++) c[i] += t * a[i];
        }
    }
}

/* expectations.f08: compute_expected_dx_1d and compute_expected_dx_nd, E (nx x n x Nsp).  top = 0, as Dynare: with two states or more, the derivative
 * with respect to a state whose choice is at the last grid point (weight 0) is lost, since the weight that the derivative replaces is still
 * counted among the zeros; top = 1 keeps it, as with one state.  The same in curly_d. */
void pydyn_hk_expected_dx(int nx, int64_t Nsp, int Ne, int n, const double *x, const int *ind, const double *w, const double *inv_h, const double *mu,
                          const int *dims, double *E, int top)
{
    int64_t Na = Nsp / Ne;
    if (n == 1) {
        size_t m = (size_t)nx * (size_t)(Na - 1);
        double *D = (double *)malloc(sizeof(double) * m * Ne), *Y = (double *)malloc(sizeof(double) * m * Ne);
        for (int64_t j = 0; j < Na - 1; j++)
            for (int e = 0; e < Ne; e++)
                for (int i = 0; i < nx; i++) D[(size_t)j * nx + i + m * e] = x[i + nx * (e + Ne * (j + 1))] - x[i + nx * (e + Ne * j)];
        gemm_nt((int)m, Ne, Ne, D, mu, Y);
        for (int64_t j = 0; j < Nsp; j++) {
            const double h = inv_h[j], *y = Y + m * (size_t)(j % Ne) + (size_t)nx * ind[j];
            for (int i = 0; i < nx; i++) E[i + nx * j] = h * y[i];
        }
        free(D); free(Y);
        return;
    }
    int K = 1 << n, stride[NMAX];
    stride[0] = 1;
    for (int k = 1; k < n; k++) stride[k] = stride[k - 1] * dims[k - 1];
    size_t m = (size_t)nx * (size_t)Na;
    double *X = (double *)malloc(sizeof(double) * m * Ne), *Y = (double *)malloc(sizeof(double) * m * Ne);
    for (int64_t j = 0; j < Na; j++) for (int e = 0; e < Ne; e++) memcpy(X + (size_t)j * nx + m * e, x + nx * (e + Ne * j), sizeof(double) * nx);
    gemm_nt((int)m, Ne, Ne, X, mu, Y);
    for (int64_t j = 0; j < Nsp; j++) {
        int low = 0, z0 = 0;
        double b0 = 1.0;
        for (int k = 0; k < n; k++) {
            double v = w[j + Nsp * k];
            low += stride[k] * ind[j + Nsp * k];
            if (v == 0.0) z0++; else b0 = b0 * v;
        }
        const double *y = Y + m * (size_t)(j % Ne);
        for (int k = 0; k < n; k++) {
            double wk = w[j + Nsp * k], b = wk != 0.0 ? b0 / wk : b0, *e = E + nx * (k + n * j);
            int up[NMAX] = {0}, z = z0 - (top && wk == 0.0), a = low;
            b = -inv_h[j + Nsp * k] * b;
            for (int i = 0; i < nx; i++) e[i] = z == 0 ? b * y[(size_t)a * nx + i] : 0.0;
            for (int t = 1; t < K; t++) {
                int f = flip_of(t);
                a += up[f] ? -stride[f] : stride[f];
                up[f] = !up[f];
                if (f == k) b = -b;
                else {
                    double v = w[j + Nsp * f];
                    if (v == 1.0) z += up[f] ? 1 : -1;
                    else if (v == 0.0) z += up[f] ? -1 : 1;
                    else b = b * (up[f] ? (1.0 - v) / v : v / (1.0 - v));
                }
                if (z == 0) for (int i = 0; i < nx; i++) e[i] = e[i] + b * y[(size_t)a * nx + i];
            }
        }
    }
    free(X); free(Y);
}

/* expectations.f08, compute_expected_y: E = B' (mu y) for S columns; the corners from pydyn_hk_corners (indices of states) */
void pydyn_hk_expected_y(int64_t Nom, int Ne, int S, int K, const int *idx, const double *beta, const double *mu, const double *y, double *E)
{
    int64_t Na = Nom / Ne;
    double *Y = (double *)malloc(sizeof(double) * (size_t)Nom);
    for (int s = 0; s < S; s++) {
        gemm_nn(Ne, (int)Na, Ne, mu, y + Nom * s, Y);
        double *e = E + Nom * s;
        for (int64_t j = 0; j < Nom; j++) e[j] = idx[j] >= 0 ? beta[j] * Y[(size_t)idx[j] * Ne + j % Ne] : 0.0;
        for (int t = 1; t < K; t++) {
            const int *id = idx + t * Nom;
            const double *b = beta + t * Nom;
            for (int64_t j = 0; j < Nom; j++) if (id[j] >= 0) e[j] = e[j] + b[j] * Y[(size_t)id[j] * Ne + j % Ne];
        }
    }
    free(Y);
}

/* curlyDs.f08, one column: the change of the distribution when the policies of the states change by a (Nom x n); out[inc * i] */
static void curly_d(int64_t Nom, int Ne, int n, const int *ind, const double *w, const double *inv_h, const double *a, const double *om, const double *mu,
                    const int *dims, double *acc, double *out, int64_t inc, int top)
{
    int64_t Na = Nom / Ne;
    memset(acc, 0, sizeof(double) * (size_t)Nom);
    if (n == 1) {
        for (int64_t m = 0; m < Nom; m++) {                 /* cells of different shocks are different: the order over j is the Fortran one */
            int64_t c = (int64_t)ind[m] * Ne + m % Ne;
            double v = inv_h[m] * om[m] * a[m];
            acc[c] = acc[c] - v;
            acc[c + Ne] = acc[c + Ne] + v;
        }
    } else {
        int K = 1 << n;
        int64_t stride[NMAX];
        stride[0] = Ne;
        for (int k = 1; k < n; k++) stride[k] = stride[k - 1] * dims[k - 1];
        for (int k = 0; k < n; k++)
            for (int64_t q = 0; q < Nom; q++) {
                int up[NMAX] = {0}, z = -(top && w[q + Nom * k] == 0.0);
                int64_t m = q % Ne;
                double b0 = 1.0;
                for (int d = 0; d < n; d++) {
                    double v = w[q + Nom * d];
                    m += stride[d] * ind[q + Nom * d];
                    if (v == 0.0) z++; else b0 = b0 * v;
                }
                double b = inv_h[q + Nom * k] * b0 * om[q];
                if (w[q + Nom * k] != 0.0) b = b / w[q + Nom * k];
                double v = -b * a[q + Nom * k];
                if (z == 0) acc[m] = acc[m] + v;
                for (int t = 1; t < K; t++) {
                    int f = flip_of(t);
                    m += up[f] ? -stride[f] : stride[f];
                    up[f] = !up[f];
                    if (f == k) v = -v;
                    else {
                        double u = w[q + Nom * f];
                        if (u == 1.0) z += up[f] ? 1 : -1;
                        else if (u == 0.0) z += up[f] ? -1 : 1;
                        else v = v * (up[f] ? (1.0 - u) / u : u / (1.0 - u));
                    }
                    if (z == 0) acc[m] = acc[m] + v;
                }
            }
    }
    for (int64_t j = 0; j < Na; j++)
        for (int e = 0; e < Ne; e++) {
            double t = 0.0;
            for (int l = 0; l < Ne; l++) t += mu[l + Ne * e] * acc[l + Ne * j];
            out[inc * (e + Ne * j)] = t;
        }
}

void pydyn_hk_curly_d(int64_t Nom, int Ne, int n, int S, const int *ind, const double *w, const double *inv_h, const double *a, const double *om,
                      const double *mu, const int *dims, double *D, int top)
{
    double *acc = (double *)malloc(sizeof(double) * (size_t)Nom), *h = (double *)malloc(sizeof(double) * (size_t)Nom * n);
    for (int s = 0; s < S; s++) {
        for (int k = 0; k < n; k++) memcpy(h + Nom * k, a + Nom * (s + (int64_t)S * k), sizeof(double) * (size_t)Nom);
        curly_d(Nom, Ne, n, ind, w, inv_h, h, om, mu, dims, acc, D + Nom * s, 1, top);
    }
    free(acc); free(h);
}

/* solve.m: the responses of the policies to news about the inputs, T periods ahead, and what they do to the aggregates and the distribution.
 * x (no x ny x Nsp) on entry the response at the date of the change; no "outputs" (the individual variables whose response is needed), of which the
 * nl "leads" (positions lead[]) are those the equations contain with a lead; cF (no x nl x Nsp).
 * exact: E[x(+1)] with the sparse matrix Phi_e in Dynare's order of the products; otherwise the shocks first, then the corners (idx, beta).
 * Phi_d (0: the two grids are the same) takes a policy to the grid of the distribution.  curlyD (T x Nom x ny), curlyY (T x ny x nix). */
void pydyn_hk_backward(int exact, int T, int no, int nl, int ny, int64_t Nsp, int Ne, const int *lead, const double *cF, double *x,
                       int K, const int *idx, const double *beta, const double *mu, const int64_t *ecp, const int *eri, const double *eva,
                       int64_t Nom, const int64_t *dcp, const int *dri, const double *dva, int ns, const int *st, int nix, const int *ix,
                       const double *hist, const int *ind, const double *w, const double *inv_h, const int *dims, double *curlyD, double *curlyY, int top)
{
    int m = nl * ny;
    size_t ms = m ? (size_t)m : 1;
    double *L = (double *)malloc(sizeof(double) * ms * (size_t)Nsp), *M = (double *)malloc(sizeof(double) * ms * (size_t)Nsp);
    double *E = (double *)malloc(sizeof(double) * ms), *acc = (double *)malloc(sizeof(double) * (size_t)Nom);
    double *h = (double *)malloc(sizeof(double) * (size_t)Nom * (size_t)(ns + 1));
    for (int s = 0; s < T; s++) {
        if (s > 0) {
            for (int64_t j = 0; j < Nsp; j++)
                for (int y = 0; y < ny; y++) for (int l = 0; l < nl; l++) L[l + nl * (y + ny * j)] = x[lead[l] + no * (y + ny * j)];
            if (!exact) for (int64_t a = 0; a < Nsp / Ne; a++) gemm_nt(m, Ne, Ne, L + (size_t)m * Ne * a, mu, M + (size_t)m * Ne * a);
            for (int64_t j = 0; j < Nsp; j++) {
                for (int i = 0; i < m; i++) E[i] = 0.0;
                if (exact)
                    for (int64_t p = ecp[j]; p < ecp[j + 1]; p++) {
                        const double v = eva[p], *q = L + (size_t)m * eri[p];
                        for (int i = 0; i < m; i++) E[i] += q[i] * v;
                    }
                else
                    for (int t = 0; t < K; t++) {
                        int a = idx[t * Nsp + j];
                        if (a < 0) continue;
                        const double v = beta[t * Nsp + j], *q = M + (size_t)m * ((size_t)a * Ne + j % Ne);
                        for (int i = 0; i < m; i++) E[i] += q[i] * v;
                    }
                gemm_nn(no, ny, nl, cF + (size_t)no * nl * j, E, x + (size_t)no * ny * j);
            }
        }
        for (int y = 0; y < ny; y++) {
            for (int k = 0; k < ns + nix; k++) {
                int o = (k < ns ? st[k] : ix[k - ns]) + no * y;
                double *g = h + Nom * (k < ns ? k : ns), c = 0.0;
                if (dcp)
                    for (int64_t j = 0; j < Nom; j++) {
                        double t = 0.0;
                        for (int64_t p = dcp[j]; p < dcp[j + 1]; p++) t += x[o + (size_t)no * ny * dri[p]] * dva[p];
                        g[j] = t;
                    }
                else for (int64_t j = 0; j < Nom; j++) g[j] = x[o + (size_t)no * ny * j];
                if (k < ns) continue;
                for (int64_t j = 0; j < Nom; j++) c += g[j] * hist[j];
                curlyY[s + T * (y + (int64_t)ny * (k - ns))] = c;
            }
            curly_d(Nom, Ne, ns, ind, w, inv_h, h, hist, mu, dims, acc, curlyD + s + (int64_t)T * Nom * y, T, top);
        }
    }
    free(L); free(M); free(E); free(acc); free(h);
}

/* F (me x T) = E' * D' with every element summed from the first row to the last, as the reference dgemm does: E (Nom x me, step einc between the
 * columns), D (T x Nom).  Blocks of 8 x 4 sums side by side. */
void pydyn_hk_seq_product(int64_t Nom, int me, int64_t einc, const double *E, int T, const double *D, double *F)
{
    double *pe = (double *)malloc(sizeof(double) * 8 * (size_t)Nom), *pd = (double *)malloc(sizeof(double) * 4 * (size_t)Nom * (size_t)((T + 3) / 4));
    for (int t = 0; t < T; t += 4)
        for (int64_t l = 0; l < Nom; l++) for (int k = 0; k < 4; k++) pd[4 * (l + Nom * (t / 4)) + k] = t + k < T ? D[t + k + T * l] : 0.0;
    for (int i = 0; i < me; i += 8) {
        for (int64_t l = 0; l < Nom; l++) for (int k = 0; k < 8; k++) pe[8 * l + k] = i + k < me ? E[l + einc * (i + k)] : 0.0;
        for (int t = 0; t < T; t += 4) {
            const double *d = pd + 4 * Nom * (t / 4);
            v2 s[4][4];
            memset(s, 0, sizeof s);
            for (int64_t l = 0; l < Nom; l++) {
                v2 e0, e1, e2, e3;
                memcpy(&e0, pe + 8 * l, 16); memcpy(&e1, pe + 8 * l + 2, 16); memcpy(&e2, pe + 8 * l + 4, 16); memcpy(&e3, pe + 8 * l + 6, 16);
                for (int k = 0; k < 4; k++) {
                    double q = d[4 * l + k];
                    v2 b = {q, q};
                    s[k][0] += e0 * b; s[k][1] += e1 * b; s[k][2] += e2 * b; s[k][3] += e3 * b;
                }
            }
            for (int k = 0; k < 4 && t + k < T; k++) for (int q = 0; q < 8 && i + q < me; q++) F[i + q + (size_t)me * (t + k)] = s[k][q / 2][q % 2];
        }
    }
    free(pe); free(pd);
}

/* ------------------------------------------------------------------------------------------------ steady state */
/* interpolation.f08, interpolate: V (M x points of the policies) -> A (M x N) */
void pydyn_hk_interpolate(int M, int64_t N, int K, const int *idx, const double *beta, const double *V, double *A)
{
    for (int t = 0; t < K; t++)
        for (int64_t j = 0; j < N; j++) {
            double *a = A + (size_t)M * j;
            int i = idx[t * N + j];
            if (t == 0) {
                if (i >= 0) for (int k = 0; k < M; k++) a[k] = beta[j] * V[(size_t)M * i + k];
                else for (int k = 0; k < M; k++) a[k] = 0.0;
            } else if (i >= 0) {
                const double b = beta[t * N + j], *v = V + (size_t)M * i;
                for (int k = 0; k < M; k++) a[k] = a[k] + b * v[k];
            }
        }
}

/* aggregate_residuals_tensor.f08, solve_distribution_tensor: iters steps of the distribution d; returns the largest change of the last one */
double pydyn_hk_forward(int64_t Nom, int Ne, int K, const int *idx, const double *beta, const double *mu, int iters, double *d)
{
    int64_t Na = Nom / Ne;
    double *acc = (double *)malloc(sizeof(double) * (size_t)Nom), *nx = (double *)malloc(sizeof(double) * (size_t)Nom), diff = 0.0;
    double *inc = (double *)malloc(sizeof(double) * (size_t)Nom), *mut = (double *)malloc(sizeof(double) * (size_t)Ne * Ne);
    for (int i = 0; i < Ne; i++) for (int j = 0; j < Ne; j++) mut[i + Ne * j] = mu[j + Ne * i];
    for (int it = 0; it < iters; it++) {
        memset(acc, 0, sizeof(double) * (size_t)Nom);
        for (int t = 0; t < K; t++) {
            const int *id = idx + t * Nom;
            const double *b = beta + t * Nom;                 /* b: the ratio to the weight of the corner before (the products start at d) */
            for (int64_t j = 0; j < Nom; j++) {
                inc[j] = t == 0 ? b[j] * d[j] : inc[j] * b[j];
                if (id[j] >= 0) acc[(size_t)id[j] * Ne + j % Ne] += inc[j];
            }
        }
        gemm_nn(Ne, (int)Na, Ne, mut, acc, nx);
        if (it == iters - 1) {
            for (int64_t j = 0; j < Nom; j++) { double q = fabs(d[j] - nx[j]); if (q > diff) diff = q; }
        }
        memcpy(d, nx, sizeof(double) * (size_t)Nom);
    }
    free(acc); free(nx); free(inc); free(mut);
    return diff;
}

/* the ratios that pydyn_hk_forward multiplies: the weight of the first corner, then r_up or r_down of the dimension that flips (1 for a hard one) */
void pydyn_hk_ratios(int64_t N, int n, const double *w, double *ratio)
{
    int K = 1 << n, up[NMAX] = {0};
    for (int64_t j = 0; j < N; j++) {
        double p = 1.0;
        for (int k = 0; k < n; k++) if (w[j + N * k] != 0.0) p = p * w[j + N * k];
        ratio[j] = p;
    }
    for (int t = 1; t < K; t++) {
        int k = flip_of(t);
        up[k] = !up[k];
        for (int64_t j = 0; j < N; j++) {
            double v = w[j + N * k];
            ratio[t * N + j] = v == 1.0 || v == 0.0 ? 1.0 : up[k] ? (1.0 - v) / v : v / (1.0 - v);
        }
    }
}

typedef struct { int n; const int *ins; int nout; const int *reg; const int *pos; } tape;       /* outputs: register -> position */
typedef void (*gesv_t)(const int *, const int *, double *, const int *, int *, double *, const int *, int *);
typedef void (*gelsd_t)(const int *, const int *, const int *, double *, const int *, double *, const int *, double *, const double *, int *, double *,
                        const int *, int *, int *);
typedef void (*gelsd64_t)(const int64_t *, const int64_t *, const int64_t *, double *, const int64_t *, double *, const int64_t *, double *,
                          const double *, int64_t *, double *, const int64_t *, int64_t *, int64_t *);
typedef struct {
    int nh, no, nmult, nx, ns, Ne, Na, nlev, maxiter, lap64;
    double tolx, tolf, factor;
    const int *state, *mult, *eq, *eqinv, *btype, *dims;
    const double *lb, *ub, *grids, *sm, *mu;
    double *r;
    int ryh, rxh;                                  /* first registers of yh (3*nh) and xh (nx) */
    const tape *aux, *resid, *jac;                 /* aux: one per level; the outputs of jac at (position in jac, or nh*nh + position in jac_next) */
    gesv_t gesv;                                   /* the reference dgesv, or 0: the factorisation below */
    void *gelsd;
} hk_model;

/* norm2 as gfortran 13 compiles it */
static double norm2(int n, const double *x)
{
    double scale = 1.0, r = 0.0;
    for (int i = 0; i < n; i++)
        if (x[i] != 0.0) {
            double a = fabs(x[i]);
            if (a > scale) { double v = scale / a; r = v * v * r + 1.0; scale = a; }
            else { double v = a / scale; r = v * v + r; }
        }
    return sqrt(r) * scale;
}
static double norm2s(int n, const double *d, const double *x)
{
    double t[n];
    for (int i = 0; i < n; i++) t[i] = d[i] * x[i];
    return norm2(n, t);
}

static int lu_solve(int n, double *A, double *b)
{
    for (int k = 0; k < n; k++) {
        int p = k;
        double m = fabs(A[k + n * k]);
        for (int i = k + 1; i < n; i++) if (fabs(A[i + n * k]) > m) { m = fabs(A[i + n * k]); p = i; }
        if (m == 0.0) return 1;
        if (p != k) {
            for (int j = 0; j < n; j++) { double t = A[k + n * j]; A[k + n * j] = A[p + n * j]; A[p + n * j] = t; }
            double t = b[k]; b[k] = b[p]; b[p] = t;
        }
        const double q = 1.0 / A[k + n * k];
        for (int i = k + 1; i < n; i++) A[i + n * k] *= q;
        for (int j = k + 1; j < n; j++) {
            const double t = A[k + n * j];
            if (t != 0.0) for (int i = k + 1; i < n; i++) A[i + n * j] -= t * A[i + n * k];
        }
        for (int i = k + 1; i < n; i++) b[i] -= b[k] * A[i + n * k];
    }
    for (int k = n - 1; k >= 0; k--) {
        b[k] /= A[k + n * k];
        for (int i = 0; i < k; i++) b[i] -= b[k] * A[i + n * k];
    }
    return 0;
}

static int min_norm(const hk_model *P, int n, double *A, double *b)
{
    double sv[n], rc = -1.0, q;
    int ret;
    if (P->lap64) {
        gelsd64_t f = (gelsd64_t)P->gelsd;
        int64_t N = n, one = 1, rank, lw = -1, iq, info;
        f(&N, &N, &one, A, &N, b, &N, sv, &rc, &rank, &q, &lw, &iq, &info);
        lw = (int64_t)q;
        double *wk = (double *)malloc(sizeof(double) * (size_t)lw);
        int64_t *iw = (int64_t *)malloc(sizeof(int64_t) * (size_t)(iq > 0 ? iq : 1));
        f(&N, &N, &one, A, &N, b, &N, sv, &rc, &rank, wk, &lw, iw, &info);
        ret = info != 0;
        free(wk); free(iw);
    } else {
        gelsd_t f = (gelsd_t)P->gelsd;
        int one = 1, rank, lw = -1, iq, info;
        f(&n, &n, &one, A, &n, b, &n, sv, &rc, &rank, &q, &lw, &iq, &info);
        lw = (int)q;
        double *wk = (double *)malloc(sizeof(double) * (size_t)lw);
        int *iw = (int *)malloc(sizeof(int) * (size_t)(iq > 0 ? iq : 1));
        f(&n, &n, &one, A, &n, b, &n, sv, &rc, &rank, wk, &lw, iw, &info);
        ret = info != 0;
        free(wk); free(iw);
    }
    return ret;
}

/* fischer_burmeister.f08 */
#define FB_EPS 1.0e-14
static inline double fb(double a, double b) { return a + b - sqrt(a * a + b * b + FB_EPS); }
static inline void fb_d(double a, double b, double *da, double *db)
{
    double r = sqrt(a * a + b * b + FB_EPS);
    *da = 1.0 - a / r;
    *db = 1.0 - b / r;
}

typedef struct { int j, e; const double *wpol; double *dpol, *res, *jac, *jacn; } point;

/* time_iteration_tensor.f08, set_het_input: the variables of the point and the expectation of the policies at the state the choice x leads to */
static void set_input(const hk_model *P, const point *q, const double *x)
{
    int nh = P->nh, ns = P->ns, ind[NMAX], up[NMAX] = {0}, dz[NMAX], z = 0;
    int64_t stride[NMAX], l = 0, N = (int64_t)P->Ne * P->Na;
    double *yh = P->r + P->ryh, w[NMAX], invh[NMAX], db[NMAX], b = 1.0;
    for (int i = 0; i < 3 * nh; i++) yh[i] = 0.0;
    const double *sm = P->sm + (size_t)(P->nx + ns) * q->j;
    for (int k = 0; k < ns; k++) yh[P->state[k]] = sm[P->nx + k];
    for (int i = 0; i < P->no; i++) yh[nh + i] = x[i];
    if (P->nlev > 0) {                       /* the shocks of the point come after this call, as in Dynare */
        const tape *a = P->aux;
        run(a->n, a->ins, P->r);
        for (int i = 0; i < a->nout; i++) yh[a->pos[i]] = P->r[a->reg[i]];
    }
    for (int i = 0; i < P->nmult; i++) yh[nh + P->mult[i]] = 0.0;
    for (int i = 0; i < P->nx; i++) P->r[P->rxh + i] = sm[i];
    const double *g = P->grids;
    for (int k = 0; k < ns; k++) {
        bracket1(P->dims[k], g, x[P->state[k]], ind + k, w + k);
        invh[k] = 1.0 / (g[ind[k] + 1] - g[ind[k]]);
        g += P->dims[k];
        stride[k] = k == 0 ? P->Ne : stride[k - 1] * P->dims[k - 1];
        l += stride[k] * ind[k];
        if (w[k] == 0.0) z++; else b = b * w[k];
    }
    l += q->e;
    double *nx = yh + 2 * nh, *D = q->dpol;
    const double *W = q->wpol;
    for (int k = 0; k < ns; k++) {
        db[k] = -invh[k] * b;
        if (w[k] != 0.0) db[k] = db[k] / w[k];
        dz[k] = z - (w[k] == 0.0);
    }
    if (z == 0) for (int i = 0; i < nh; i++) nx[i] = nx[i] + b * W[l + N * i];
    for (int i = 0; i < nh * ns; i++) D[i] = 0.0;
    for (int k = 0; k < ns; k++) if (dz[k] == 0) for (int i = 0; i < nh; i++) D[i + nh * k] = D[i + nh * k] + db[k] * W[l + N * i];
    for (int t = 1; t < 1 << ns; t++) {
        int f = flip_of(t);
        db[f] = -db[f];
        l += up[f] ? -stride[f] : stride[f];
        up[f] = !up[f];
        if (w[f] == 1.0 || w[f] == 0.0) {
            int s = (w[f] == 1.0) == up[f] ? 1 : -1;
            z += s;
            for (int k = 0; k < ns; k++) if (k != f) dz[k] += s;
        } else {
            double r = up[f] ? (1.0 - w[f]) / w[f] : w[f] / (1.0 - w[f]);
            b = b * r;
            for (int k = 0; k < ns; k++) if (k != f) db[k] = db[k] * r;
        }
        if (z == 0) for (int i = 0; i < nh; i++) nx[i] = nx[i] + b * W[l + N * i];
        for (int k = 0; k < ns; k++) if (dz[k] == 0) for (int i = 0; i < nh; i++) D[i + nh * k] = D[i + nh * k] + db[k] * W[l + N * i];
    }
}

/* the residuals of the point at x, with the bounds in the Fischer-Burmeister form */
static void residual(const hk_model *P, const point *q, const double *x, double *f)
{
    set_input(P, q, x);
    run(P->resid->n, P->resid->ins, P->r);
    for (int i = 0; i < P->no; i++) q->res[i] = P->r[P->resid->reg[P->eq[i]]];
    for (int i = 0; i < P->no; i++) {
        double v = q->res[i];
        switch (P->btype[i]) {
        case 0: f[i] = -v; break;
        case 1: f[i] = fb(x[i] - P->lb[i], v); break;
        case 2: f[i] = fb(P->ub[i] - x[i], -v); break;
        default: f[i] = fb(x[i] - P->lb[i], fb(P->ub[i] - x[i], -v));
        }
    }
}

/* their derivatives; residual() has run at the same x */
static void jacobian(const hk_model *P, const point *q, const double *x, double *J)
{
    int nh = P->nh, n = P->no;
    const tape *a = P->jac;
    double *A = q->jac, *B = q->jacn;
    memset(A, 0, sizeof(double) * (size_t)nh * nh);
    memset(B, 0, sizeof(double) * (size_t)nh * nh);
    run(a->n, a->ins, P->r);
    for (int i = 0; i < a->nout; i++) {
        double v = P->r[a->reg[i]];
        int p = a->pos[i];
        if (v == 0.0) continue;                                             /* sparse() keeps no zeros */
        if (p < nh * nh) A[p] = v; else B[p - nh * nh] = v;
    }
    for (int k = 0; k < P->ns; k++) {
        double *c = A + (size_t)nh * P->state[k];
        const double *d = q->dpol + nh * k;
        for (int j = 0; j < nh; j++) { const double t = d[j], *b = B + (size_t)nh * j; for (int i = 0; i < nh; i++) c[i] += t * b[i]; }
    }
    for (int i = 0; i < n; i++) {
        double da, db, v = q->res[i];
        if (P->btype[i] == 0) for (int j = 0; j < n; j++) J[i + n * j] = -A[i + nh * j];
        else if (P->btype[i] == 1) {
            fb_d(x[i] - P->lb[i], v, &da, &db);
            for (int j = 0; j < n; j++) J[i + n * j] = i == j ? da + db * A[i + nh * j] : db * A[i + nh * j];
        } else if (P->btype[i] == 2) {
            fb_d(P->ub[i] - x[i], -v, &da, &db);
            for (int j = 0; j < n; j++) J[i + n * j] = i == j ? da * -1.0 + db * -A[i + nh * j] : db * -A[i + nh * j];
        } else {
            double oa, ob, u = P->ub[i] - x[i];
            fb_d(u, -v, &da, &db);
            fb_d(x[i] - P->lb[i], fb(u, -v), &oa, &ob);
            for (int j = 0; j < n; j++) {
                double t = i == j ? da * -1.0 + db * -A[i + nh * j] : db * -A[i + nh * j];
                J[i + n * j] = i == j ? oa + ob * t : ob * t;
            }
        }
    }
}

/* trust_region.f08: trust_region_solve with its dogleg.  Returns the exit code of the Fortran code (6: the least-squares step failed) */
static int trust_region(const hk_model *P, const point *q, double *x)
{
    const int n = P->no, one = 1;
    double fvec[n], J[n * n], jcn[n], dg[n], gn[n], fn, delta = 0.0, xnorm, R[n * n];
    int ipiv[n], fresh, niter = 1, ncsucc = 0, ncslow = 0, info = 0;
#define NORMS(have) do { if (!(have)) residual(P, q, x, fvec); jacobian(P, q, x, J); fresh = 1; fn = norm2(n, fvec); \
        for (int i_ = 0; i_ < n; i_++) jcn[i_] = norm2(n, J + n * i_); } while (0)
#define ANYNAN(bad) do { bad = 0; for (int i_ = 0; i_ < n; i_++) if (fvec[i_] != fvec[i_]) bad = 1; \
        for (int i_ = 0; i_ < n * n; i_++) if (J[i_] != J[i_]) bad = 1; } while (0)
    int bad;
    NORMS(0);
    ANYNAN(bad);
    if (bad) return 0;
    if (norm2(n, fvec) < P->tolf) return -1;
    while (info == 0) {
        if (niter == 1) for (int i = 0; i < n; i++) dg[i] = jcn[i] != 0.0 ? jcn[i] : 1.0;
        else for (int i = 0; i < n; i++) { double t = 0.1 * dg[i]; dg[i] = t > jcn[i] ? t : jcn[i]; }
        double p[n], x2[n], f2[n], w[n], pnorm, fn2, actred, prered, ratio;
        xnorm = norm2s(n, dg, x);
        if (niter == 1) { delta = xnorm > 0 ? xnorm : 1.0; delta = delta * P->factor; }
        /* dogleg */
        if (fresh) {
            int st;
            memcpy(gn, fvec, sizeof gn);
            memcpy(R, J, sizeof R);
            if (P->gesv) P->gesv(&n, &one, R, &n, ipiv, gn, &n, &st); else st = lu_solve(n, R, gn);
            if (st != 0) {
                memcpy(gn, fvec, sizeof gn);
                memcpy(R, J, sizeof R);
                if (min_norm(P, n, R, gn)) return 6;
            }
        }
        fresh = 0;
        double xn = norm2s(n, dg, gn);
        if (xn <= delta) memcpy(p, gn, sizeof p);
        else {
            double s[n], t[n], sn, snm, alpha;
            for (int j = 0; j < n; j++) { double c = 0.0; for (int i = 0; i < n; i++) c += J[i + n * j] * fvec[i]; s[j] = c / dg[j]; }
            sn = norm2(n, s);
            if (sn > 0) {
                for (int i = 0; i < n; i++) s[i] = s[i] / sn / dg[i];
                for (int i = 0; i < n; i++) t[i] = 0.0;
                for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) t[i] += s[j] * J[i + n * j];
                double tn = norm2(n, t);
                snm = sn / (tn * tn);
                if (snm < delta) {
                    double bn = norm2(n, fvec), dxn = delta / xn, snmd = snm / delta, tmp = bn / sn * (bn / xn) * snmd;
                    alpha = dxn * (1 - snmd * snmd) / (tmp - dxn * (snmd * snmd) + sqrt((tmp - dxn) * (tmp - dxn) + (1 - dxn * dxn) * (1 - snmd * snmd)));
                } else alpha = 0;
            } else { alpha = delta / xn; snm = 0; }
            double c = (1 - alpha) * (snm < delta ? snm : delta);
            for (int i = 0; i < n; i++) p[i] = alpha * gn[i] + c * s[i];
        }
        for (int i = 0; i < n; i++) p[i] = -p[i];
        pnorm = norm2s(n, dg, p);
        for (int i = 0; i < n; i++) x2[i] = x[i] + p[i];
        residual(P, q, x2, f2);
        fn2 = norm2(n, f2);
        if (fn2 < P->tolf) { memcpy(x, x2, sizeof x2); return 1; }
        if (fn2 < fn) { double t = fn2 / fn; actred = 1 - t * t; } else actred = -1;
        memcpy(w, fvec, sizeof w);
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) w[i] += p[j] * J[i + n * j];
        double t = norm2(n, w);
        if (t < fn) { t = t / fn; prered = 1 - t * t; } else prered = 0;
        ratio = prered > 0 ? actred / prered : 0;
        if (niter == 1 && pnorm < delta) delta = pnorm;
        if (ratio < 0.1) { delta = delta / 2; ncsucc = 0; }
        else {
            ncsucc++;
            if (fabs(1 - ratio) <= 0.1) delta = 2 * pnorm;
            else if (ratio >= 0.5 || ncsucc > 1) delta = delta > 2 * pnorm ? delta : 2 * pnorm;
        }
        if (ratio >= 1e-4) {
            double x0[n];
            memcpy(x0, x, sizeof x0);
            memcpy(x, x2, sizeof x2);
            memcpy(fvec, f2, sizeof f2);                                     /* the residual at x is known: only the derivatives are new */
            NORMS(1);
            ANYNAN(bad);
            if (bad) {
                memcpy(x, x0, sizeof x0);
                NORMS(0);
                delta = delta / 2;
                ncslow++;
                niter++;
                continue;
            }
            xnorm = norm2s(n, dg, x);
        }
        ncslow++;
        if (actred >= 0.001) ncslow = 0;
        niter++;
        if (niter == P->maxiter) { info = 2; continue; }
        if (delta <= P->tolx * xnorm) { info = 3; continue; }
        if (P->tolx > 0 && (0.1 * delta > pnorm ? 0.1 * delta : pnorm) <= 10 * 2.220446049250313e-16 * xnorm) { info = 5; continue; }
        if (ncslow == 15) info = 4;
    }
    return info;
}

/* time_iteration_tensor.f08, solve_household_all_points: the points from..to-1 of one step */
typedef struct { hk_model P; const double *old, *W; double *new_; int64_t from, to, at, nfail; int stop, code; } sweep_part;
static void *sweep_points(void *arg)
{
    sweep_part *a = (sweep_part *)arg;
    const hk_model *P = &a->P;
    int nh = P->nh, Ne = P->Ne;
    double *wk = (double *)malloc(sizeof(double) * ((size_t)nh * P->ns + (size_t)nh + 2 * (size_t)nh * nh));
    point q = {0, 0, a->W, wk, wk + nh * P->ns, wk + nh * P->ns + nh, wk + nh * P->ns + nh + nh * nh};
    double x[P->no], *yh = P->r + P->ryh, *new_ = a->new_;
    a->at = a->nfail = a->code = 0;
    for (int64_t j = a->from; j < a->to; j++) {
        q.j = (int)j;
        q.e = (int)(j % Ne);
        memcpy(x, a->old + nh * j, sizeof(double) * P->no);
        int info = trust_region(P, &q, x);
        if (info != 1 && info != -1) {
            ++a->nfail;
            a->code = info;
            if (a->stop || info == 6) { memcpy(new_ + nh * j, x, sizeof(double) * P->no); a->at = j + 1; break; }
        }
        for (int i = 0; i < P->no; i++) yh[nh + i] = x[i];
        for (int l = 0; l < P->nlev; l++) {
            const tape *t = P->aux + l;
            run(t->n, t->ins, P->r);
            for (int i = 0; i < t->nout; i++) yh[t->pos[i]] = P->r[t->reg[i]];
        }
        for (int i = 0; i < nh; i++) new_[i + nh * j] = yh[nh + i];
        for (int i = 0; i < P->nmult; i++) new_[P->mult[i] + nh * j] = 0.0;
    }
    free(wk);
    return NULL;
}

/* one step of the time iteration, old (nh x Nsp) -> new.  Stops at the first point whose solver fails if stop is set: its number + 1 (0: all done),
 * with the exit code in *code; *nfail counts the points that failed.  threads > 1: the points in blocks, each with registers of its own (nreg of
 * them); a point does not depend on the others, so that the numbers are the same. */
#define MAX_THREADS 64
int64_t pydyn_hk_sweep(const hk_model *P, const double *old, double *new_, int stop, int *code, int64_t *nfail, int threads, int nreg)
{
    int nh = P->nh, Ne = P->Ne;
    int64_t N = (int64_t)Ne * P->Na, ret = 0;
    double *W = (double *)malloc(sizeof(double) * (size_t)N * nh), *O = (double *)malloc(sizeof(double) * (size_t)N);
    for (int i = 0; i < nh; i++) {
        for (int64_t j = 0; j < N; j++) O[j] = old[i + nh * j];
        gemm_nn(Ne, P->Na, Ne, P->mu, O, W + N * i);
    }
    free(O);
    if (threads > MAX_THREADS) threads = MAX_THREADS;
    if (threads < 1) threads = 1;
    sweep_part part[MAX_THREADS];
    pthread_t id[MAX_THREADS];
    int started[MAX_THREADS] = {0};
    double *R = threads > 1 ? (double *)malloc(sizeof(double) * (size_t)nreg * (threads - 1)) : NULL;
    if (!R) threads = 1;
    for (int t = 0; t < threads; t++) {
        sweep_part a = {*P, old, W, new_, N * t / threads, N * (t + 1) / threads, 0, 0, stop, 0};
        if (t) { a.P.r = R + (size_t)nreg * (t - 1); memcpy(a.P.r, P->r, sizeof(double) * (size_t)nreg); }
        part[t] = a;
    }
    for (int t = 1; t < threads; t++) started[t] = pthread_create(id + t, NULL, sweep_points, part + t) == 0;
    sweep_points(part);
    for (int t = 1; t < threads; t++) if (started[t]) pthread_join(id[t], NULL); else sweep_points(part + t);
    *nfail = 0;
    for (int t = 0; t < threads; t++) {                                      /* what one thread would report: it ends at the first point that stops */
        *nfail += part[t].nfail;
        if (part[t].nfail) *code = part[t].code;
        if (part[t].at) { ret = part[t].at; break; }
    }
    free(W); free(R);
    return ret;
}
