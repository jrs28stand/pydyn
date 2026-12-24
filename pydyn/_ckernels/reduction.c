/* Cycle reduction and logarithmic reduction without the zero columns of the lagged and led matrices: pydyn/reduction.py,
 * _cycle_reduction_columns and _logarithmic_reduction_columns, statement for statement (the definitions; the algorithms are those of
 * Dynare 7.2's mex files, see there).  Matrices in Fortran order.  Products and solves by numpy's OpenBLAS. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t bint;
typedef void (*gemm_t)(int, int, int, bint, bint, bint, double, const double *, bint, const double *, bint, double, double *, bint);
typedef void (*gesv_t)(bint *, bint *, double *, bint *, bint *, double *, bint *, bint *);
static gemm_t c_gemm;
static gesv_t f_gesv;

void pydyn_red_set_blas(void *gemm, void *gesv) { c_gemm = (gemm_t)gemm; f_gesv = (gesv_t)gesv; }

/* C = A * B, A (m x k), B (k x p) */
static void mul(bint m, bint k, bint p, const double *A, bint la, const double *B, bint lb, double *C, bint lc)
{
    if (!m || !p) return;
    if (!k) { for (bint j = 0; j < p; j++) memset(C + j * lc, 0, m * sizeof(double)); return; }
    c_gemm(102, 111, 111, m, p, k, 1.0, A, la, B, lb, 0.0, C, lc);
}

static double norm1(bint m, bint n, const double *A)
{
    double big = 0.0;
    for (bint j = 0; j < n; j++) {
        double t = 0.0;
        for (bint i = 0; i < m; i++) t += fabs(A[j * m + i]);
        if (!(t <= big)) big = t;                              /* NaN stays */
        if (isnan(big)) return big;
    }
    return big;
}

static bint rows(bint n, bint a, bint k, const double *A, bint *r)
{
    bint m = 0;
    for (bint i = 0; i < n; i++) for (bint j = a; j < a + k; j++) if (A[j * n + i] != 0.0) { r[m++] = i; break; }
    return m;
}

/* The lagged matrix has its non-zeros in the columns s0 .. s0 + s - 1, the led one in f0 .. f0 + f - 1.  X (n x s): those columns of the
 * solution.  0; 1: does not simply converge (or no memory). */
int pydyn_cycle_reduction(bint n, bint s0, bint s, bint f0, bint f, const double *A0, const double *A1, const double *A2, double tol,
                          bint max_it, double *X, bint *its)
{
    bint m = s + f, st = 1, info = 0, nn = n;
    double *w = malloc((size_t)(3 * n * n + 5 * n * m + 1) * sizeof(double));
    bint *ip = malloc((size_t)(3 * n + 1) * sizeof(bint)), *r0 = ip + n, *r2 = ip + 2 * n;
    if (!w || !ip) goto end;
    double *A1i = w, *Ahat = A1i + n * n, *lu = Ahat + n * n, *x = lu + n * n, *a0 = x + n * m, *a2 = a0 + n * m, *Q0 = a2 + n * m, *Q2 = Q0 + n * m;
    bint n0 = rows(n, s0, s, A0, r0), n2 = rows(n, f0, f, A2, r2);
    memcpy(A1i, A1, n * n * sizeof(double)); memcpy(Ahat, A1, n * n * sizeof(double));
    for (bint j = 0; j < s; j++) for (bint i = 0; i < n0; i++) a0[j * n0 + i] = A0[(s0 + j) * n + r0[i]];
    for (bint j = 0; j < f; j++) for (bint i = 0; i < n2; i++) a2[j * n2 + i] = A2[(f0 + j) * n + r2[i]];
    for (bint it = 0; it <= max_it; it++) {
        memset(x, 0, n * m * sizeof(double));
        for (bint j = 0; j < s; j++) for (bint i = 0; i < n0; i++) x[j * n + r0[i]] = a0[j * n0 + i];
        for (bint j = 0; j < f; j++) for (bint i = 0; i < n2; i++) x[(s + j) * n + r2[i]] = a2[j * n2 + i];
        memcpy(lu, A1i, n * n * sizeof(double));
        f_gesv(&nn, &m, lu, &nn, ip, x, &nn, &info);
        if (info) goto end;
        mul(n0, s, m, a0, n0, x + s0, n, Q0, n0);
        mul(n2, f, m, a2, n2, x + f0, n, Q2, n2);
        for (bint j = 0; j < f; j++) for (bint i = 0; i < n0; i++) A1i[(f0 + j) * n + r0[i]] -= Q0[(s + j) * n0 + i];
        for (bint j = 0; j < s; j++) for (bint i = 0; i < n2; i++) {
            A1i[(s0 + j) * n + r2[i]] -= Q2[j * n2 + i];
            Ahat[(s0 + j) * n + r2[i]] -= Q2[j * n2 + i];
        }
        for (bint k = 0; k < n0 * s; k++) a0[k] = -Q0[k];
        for (bint k = 0; k < n2 * f; k++) a2[k] = -Q2[n2 * s + k];
        double c = norm1(n0, s, a0), c2 = norm1(n2, f, a2);
        if (!isfinite(c + c2)) goto end;
        if (c < tol && c2 < tol) {
            for (bint k = 0; k < n * s; k++) X[k] = -A0[s0 * n + k];
            f_gesv(&nn, &s, Ahat, &nn, ip, X, &nn, &info);
            if (info) goto end;
            for (bint k = 0; k < n * s; k++) if (!isfinite(X[k])) goto end;
            *its = it + 1;
            st = 0;
            goto end;
        }
    }
end:
    free(w); free(ip);
    return (int)st;
}

/* A0 (lagged), A1, A2 (led) as above */
int pydyn_logarithmic_reduction(bint n, bint s0, bint s, bint f0, bint f, const double *A0, const double *A1, const double *A2, double tol,
                                bint max_it, double *X, bint *its)
{
    bint m = s + f, st = 1, info = 0, nn = n;
    double *w = malloc((size_t)(n * n + 7 * n * m + 1) * sizeof(double));
    bint *ip = malloc((size_t)(n + 1) * sizeof(bint));
    if (!w || !ip) goto end;
    double *M = w, *d = M + n * n, *t = d + n * m, *G = t + n * m, *P = G + n * s, *Q = P + n * f, *step = Q + n * m;
    for (bint k = 0; k < n * n; k++) M[k] = -A1[k];
    memcpy(d, A0 + s0 * n, n * s * sizeof(double)); memcpy(d + n * s, A2 + f0 * n, n * f * sizeof(double));
    f_gesv(&nn, &m, M, &nn, ip, d, &nn, &info);
    if (info) goto end;
    memcpy(G, d, n * s * sizeof(double)); memcpy(P, d + n * s, n * f * sizeof(double));
    for (bint it = 0; it <= max_it; it++) {
        double *D0 = d, *D2 = d + n * s, *swap;
        memset(M, 0, n * n * sizeof(double));
        for (bint i = 0; i < n; i++) M[i * n + i] = 1.0;
        mul(n, s, f, D0, n, D2 + s0, n, Q, n);
        for (bint k = 0; k < n * f; k++) M[f0 * n + k] -= Q[k];
        mul(n, f, s, D2, n, D0 + f0, n, Q, n);
        for (bint k = 0; k < n * s; k++) M[s0 * n + k] -= Q[k];
        mul(n, s, s, D0, n, D0 + s0, n, t, n);
        mul(n, f, f, D2, n, D2 + f0, n, t + n * s, n);
        f_gesv(&nn, &m, M, &nn, ip, t, &nn, &info);
        if (info) goto end;
        mul(n, f, s, P, n, t + f0, n, step, n);
        double c = 0.0;
        for (bint j = 0; j < s; j++) {
            double u = 0.0;
            for (bint i = 0; i < n; i++) { double g = G[j * n + i], h = g + step[j * n + i]; u += fabs(h - g); step[j * n + i] = h; }
            if (!isfinite(u)) goto end;
            if (u > c) c = u;
        }
        if (c < tol) {
            memcpy(X, G, n * s * sizeof(double));
            *its = it + 1;
            st = 0;
            goto end;
        }
        memcpy(G, step, n * s * sizeof(double));
        mul(n, f, f, P, n, t + n * s + f0, n, Q, n);
        memcpy(P, Q, n * f * sizeof(double));
        swap = d; d = t; t = swap;
    }
end:
    free(w); free(ip);
    return (int)st;
}
