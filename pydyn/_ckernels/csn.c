/* This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
 *
 * The pruned skewed Kalman filter (pydyn/skewed_kalman.py: kalman_filter without the rank deficiency transform, with the approximation
 * of Mendell and Elston) and that approximation (pydyn/skew_normal.py: log_mvncdf_mendell_elston), operation for operation: every
 * element of a matrix product is the sum in the order of the inner index, as the reference BLAS forms it, so the results are Octave's
 * bit for bit when dgesvd is the reference LAPACK's.  Matrices are column-major.  Built without fused multiply-adds.
 *
 * ``fast`` (the default mode, reflapack.regroup()): the approximation works on the unscaled conditional covariances, column by column, and
 * only one triangle of the symmetric matrices is formed; the last digits differ. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
#define CLONES __attribute__((target_clones("avx512f", "avx2", "default"), optimize("O3")))
typedef long I;

int pydyn_ola_inv_det_rcond(int n, const double *F, int want_inv, int shared_type, double *rc_out, double *det_out, double *iF);
typedef void (*gesvd_t)(const char *, const char *, const int *, const int *, double *, const int *, double *, double *, const int *,
                        double *, const int *, double *, const int *, int *, size_t, size_t);

static volatile double TWO = 2.0;                 /* (gcc turns pow (x, 2.0) into x*x, the C library's pow does not round alike) */
static double sq(double x) { return pow(x, TWO); }

/* C (m x n) = A (m x k) * B (k x n) */
CLONES static void mul(I m, I k, I n, const double *restrict A, const double *restrict B, double *restrict C)
{
    for (I j = 0; j < n; j++) {
        double *restrict c = C + j * m;
        const double *b = B + j * k;
        for (I i = 0; i < m; i++) c[i] = 0.0;
        for (I l = 0; l < k; l++) {
            const double t = b[l], *restrict a = A + l * m;
            for (I i = 0; i < m; i++) c[i] += t * a[i];
        }
    }
}

/* C (m x n) = A (m x k) * B' (B n x k) */
CLONES static void mult(I m, I k, I n, const double *restrict A, const double *restrict B, double *restrict C)
{
    for (I j = 0; j < n; j++) {
        double *restrict c = C + j * m;
        for (I i = 0; i < m; i++) c[i] = 0.0;
        for (I l = 0; l < k; l++) {
            const double t = B[j + l * n], *restrict a = A + l * m;
            for (I i = 0; i < m; i++) c[i] += t * a[i];
        }
    }
}

/* the elements of C (n x n) on and below the diagonal, += A * B' (A, B n x k) */
CLONES static void add_lower(I n, I k, const double *restrict A, const double *restrict B, double *restrict C)
{
    for (I j = 0; j < n; j++) {
        double *restrict c = C + j * n;
        I l = 0;
        for (; l + 4 <= k; l += 4) {
            const double *restrict a = A + l * n, *b = B + j + l * n, b0 = b[0], b1 = b[n], b2 = b[2 * n], b3 = b[3 * n];
            for (I i = j; i < n; i++) c[i] += (b0 * a[i] + b1 * a[i + n]) + (b2 * a[i + 2 * n] + b3 * a[i + 3 * n]);
        }
        for (; l < k; l++) {
            const double *restrict a = A + l * n, b0 = B[j + l * n];
            for (I i = j; i < n; i++) c[i] += b0 * a[i];
        }
    }
}

/* 0.5*(A + A') */
static void symmetrise(I n, double *A)
{
    for (I j = 0; j < n; j++) for (I i = 0; i <= j; i++) A[i + j * n] = A[j + i * n] = 0.5 * (A[i + j * n] + A[j + i * n]);
}

static void mirror(I n, double *A)
{
    for (I j = 0; j < n; j++) for (I i = j + 1; i < n; i++) A[j + i * n] = A[i + j * n];
}

/* One step of the approximation on the trailing block: R (ld, column-major, lower triangle) of order m whose first row and column go. */
CLONES static void me_step(I m, I ld, double *restrict R, const double *restrict r, const double *restrict s, double az, double a)
{
    for (I j = 1; j < m; j++) {
        double *restrict c = R + j * ld;
        const double rj = r[j], sj = s[j];
        for (I i = j; i < m; i++) c[i] = (c[i] - (r[i] * rj) * az * a) / (s[i] * sj);
    }
}

/* u[i] -= sum over l < k of c[l]*U[i + col[l]*ld], i = i0 .. n-1 */
CLONES static void me_column(I i0, I n, I k, I ld, const double *restrict U, const I *col, const double *restrict c, double *restrict u)
{
    I l = 0;
    for (; l + 4 <= k; l += 4) {
        const double *restrict a0 = U + col[l] * ld, *restrict a1 = U + col[l + 1] * ld, *restrict a2 = U + col[l + 2] * ld,
                     *restrict a3 = U + col[l + 3] * ld, c0 = c[l], c1 = c[l + 1], c2 = c[l + 2], c3 = c[l + 3];
        for (I i = i0; i < n; i++) u[i] -= (c0 * a0[i] + c1 * a1[i]) + (c2 * a2[i] + c3 * a3[i]);
    }
    for (; l < k; l++) {
        const double *restrict a = U + col[l] * ld, c0 = c[l];
        for (I i = i0; i < n; i++) u[i] -= c0 * a[i];
    }
}

CLONES static void me_update(I i0, I n, const double *restrict u, double az, double gd, double *restrict z, double *restrict d)
{
    for (I i = i0; i < n; i++) z[i] += az * u[i];
    for (I i = i0; i < n; i++) d[i] -= gd * (u[i] * u[i]);
}

CLONES static int me_check(I i0, I n, double cut, const double *restrict z, const double *restrict d)
{
    double worst = 0.0;
    for (I i = i0; i < n; i++) { const double q = z[i] * z[i] - cut * cut * d[i]; worst = worst > q ? worst : q; }
    return worst > 0.0;
}

/* The approximation for a matrix that need not be scaled to correlations: S (n x n, lower triangle), x: log P(N(0, S) <= x).  The conditional
 * covariances stay unscaled, S - S(:,1)*S(1,:)*g/S(1,1), and are formed one column at a time when the column is needed (the same sums, as in a
 * left-looking factorisation), so nothing is divided element by element.  A step whose density is below 1e-100 changes nothing in double
 * precision and is left out (its products are denormal numbers, which are slow).  w: 4 n doubles; the columns of S are overwritten. */
static int me_unscaled(I n, double *S, double *z, double cut1, double cut2, double *w, double *out)
{
    const double root2 = sqrt(2.0), root2pi = sqrt(2.0 * PI);
    double *d = w, *g = w + n, *c = w + 2 * n, L = 0.0;
    I *col = (I *)(w + 3 * n), nc = 0;
    for (I i = 0; i < n; i++) {
        d[i] = S[i + i * n];
        if (d[i] < 0) return 1;
        const double top = cut1 * sqrt(d[i]);
        if (z[i] > top) z[i] = top;
        if (z[i] < -top) z[i] = -top;
    }
    for (I k = 0; k < n; k++) {
        double *u = S + k * n;
        const double s = sqrt(d[k]), x = z[k] / s, cdf = erfc(-x / root2) / 2, pdf = exp(-x * x / 2) / root2pi;
        L += log(cdf);
        if (k == n - 1) break;
        if (pdf < 1e-100) continue;
        for (I l = 0; l < nc; l++) c[l] = g[l] * S[k + col[l] * n];
        me_column(k + 1, n, nc, n, S, col, c, u);
        const double a = pdf / cdf, gk = (a + x) * a / d[k];
        g[nc] = gk;
        col[nc++] = k;
        me_update(k + 1, n, u, a / s, gk, z, d);
        for (I i = k + 1; i < n; i++) if (d[i] < 0) return 1;
        if (me_check(k + 1, n, cut2, z, d))
            for (I i = k + 1; i < n; i++) {
                const double top = cut2 * sqrt(d[i]);
                if (z[i] > top) z[i] = top;
                if (z[i] < -top) z[i] = -top;
            }
    }
    *out = L;
    return 0;
}

/* log_mvncdf_mendell_elston(Z, R): Z (n) and the lower triangle of the symmetric R (n x n) are overwritten; w: 4 n doubles.  Returns 1 where
 * Octave's erfc stops (a negative variance), else 0. */
int pydyn_mendell_elston(int64_t n, double *Z, double *R, double cut1, double cut2, int fast, double *w, double *out)
{
    const double root2 = sqrt(2.0), root2pi = sqrt(2.0 * PI);
    double *r = w, *s = w + n;
    if (fast) return me_unscaled(n, R, Z, cut1, cut2, w, out);
    for (I i = 0; i < n; i++) { if (Z[i] > cut1) Z[i] = cut1; if (Z[i] < -cut1) Z[i] = -cut1; }
    double z = Z[0], cdf = erfc(-z / root2) / 2, pdf = exp(-sq(z) / 2) / root2pi, L = log(cdf);
    for (I m = n; m > 1; m--) {
        const double a = pdf / cdf, az = a + z;
        int neg = 0;
        for (I i = 0; i < m; i++) r[i] = R[i];
        for (I i = 1; i < m; i++) {
            const double d = R[i + i * n] - (r[i] * r[i]) * az * a;
            neg |= d < 0;
            s[i] = sqrt(d);
        }
        if (neg) return 1;
        for (I i = 1; i < m; i++) Z[i] = (Z[i] + a * r[i]) / s[i];
        for (I i = 1; i < m; i++) { if (Z[i] > cut2) Z[i] = cut2; if (Z[i] < -cut2) Z[i] = -cut2; }
        me_step(m, n, R, r, s, az, a);
        R += n + 1;
        Z++;
        z = Z[0];
        cdf = erfc(-z / root2) / 2;
        pdf = exp(-sq(z) / 2) / root2pi;
        L += log(cdf);
    }
    *out = L;
    return 0;
}

/* log P(N(0, cov) <= x) after the scaling to a correlation matrix; cov (n x n) and x are overwritten */
CLONES static int log_cdf(I n, double *cov, double *x, int fast, double *w, double *out)
{
    if (n == 0) { *out = 0.0; return 0; }
    if (fast) return me_unscaled(n, cov, x, 6.0, 38.0, w, out);
    for (I i = 0; i < n; i++) {
        const double d = cov[i + i * n];
        if (d < 0) return 1;
        w[i] = 1.0 / sqrt(d);
    }
    for (I i = 0; i < n; i++) x[i] = w[i] * x[i];
    for (I j = 0; j < n; j++) for (I i = 0; i < n; i++) cov[i + j * n] = (w[i] * cov[i + j * n]) * w[j];
    symmetrise(n, cov);
    return pydyn_mendell_elston(n, x, cov, 6.0, 38.0, fast, w, out);
}

/* log (mvncdf (x, nu, cov)) as the filter calls it, x holding x - nu: 0 without a dimension, the normal distribution function for one;
 * 1 where Octave's package stops (a variance that is not positive); with two and more dimensions, given as columns, kind: 5, where the package
 * stops as well, or 2, left to Python */
static int log_mvncdf(I n, const double *cov, const double *x, int kind, double *out)
{
    if (n == 0) { *out = 0.0; return 0; }
    if (n > 1) return kind;
    if (!(cov[0] > 0)) return 1;
    const double p = 0.5 * erfc(-(x[0] / sqrt(cov[0])) / sqrt(2.0));
    *out = log(p);
    return 0;
}

/* The gradient of the distribution function of N(0, D1) at -nu, as csn_mean.m takes it: der[j] = density of variable j times the
 * distribution function of the others given j.  D1 (q x q).  Returns 0, 1 (Octave's erfc stops) or 4 (no memory). */
int pydyn_csn_gradient(int64_t q, const double *D1, const double *nu, int fast, double *der)
{
    const I n = q - 1;
    double *V = (double *)malloc(sizeof(double) * (size_t)(q * q + 6 * q + 1)), *x = V + q * q, *w = x + q, L;
    if (!V) return 4;
    int ret = 0;
    for (I j = 0; j < q && !ret; j++) {
        const double djj = D1[j + j * q], nq = -nu[j], *cj = D1 + j * q, s = sqrt(djj);
        if (!(s > 0) || !isfinite(s)) { ret = 2; break; }
        for (I b = 0, c = 0; b < q; b++) {
            if (b == j) continue;
            const double *cb = D1 + b * q, dj = D1[j + b * q];
            double *v = V + c * n;
            x[c++] = -nu[b] - (cj[b] * nq) / djj;
            for (I i = 0; i < j; i++) v[i] = cb[i] - (cj[i] / djj) * dj;
            for (I i = j + 1; i < q; i++) v[i - 1] = cb[i] - (cj[i] / djj) * dj;
        }
        const double t1 = pow(2.0 * PI, -1.0 / 2.0) * exp(-sq((nq - 0.0) / s) / 2) / s;
        if (n == 0) der[j] = t1;
        else {
            ret = log_cdf(n, V, x, fast, w, &L);
            der[j] = t1 * exp(L);
        }
    }
    free(V);
    return ret;
}

/* pinv (A) of Octave (Matrix::pseudo_inverse) for a square matrix of order n; A is overwritten.  work: lwork + 2 n*n + n + n*n doubles */
static int pinv(gesvd_t gesvd, I n, double *A, double *X, double *work, int lwork)
{
    double *U = work + lwork, *Vt = U + n * n, *s = Vt + n * n, *V = s + n;
    int nn = (int)n, info = 0;
    gesvd("S", "S", &nn, &nn, A, &nn, s, U, &nn, Vt, &nn, work, &lwork, &info, 1, 1);
    if (info) return 1;
    double tol = (double)n * s[0] * 2.220446049250313e-16;
    if (tol == 0) tol = 2.2250738585072014e-308;
    I r = n;
    while (r > 0 && s[r - 1] < tol) r--;
    if (r == 0) { memset(X, 0, sizeof(double) * (size_t)(n * n)); return 0; }
    for (I k = 0; k < r; k++) {
        const double d = 1.0 / s[k];
        for (I i = 0; i < n; i++) V[i + k * n] = Vt[k + i * n] * d;
    }
    mult(n, r, n, V, U, X);
    return 0;
}

/* ord: the numbers of the observed variables in the order of the state vector */
static void order_rows(int pp, const int *z, int *ord)
{
    for (int i = 0; i < pp; i++) {
        int k = i;
        while (k > 0 && z[ord[k - 1]] > z[i]) { ord[k] = ord[k - 1]; k--; }
        ord[k] = i;
    }
}

/* The filter.  Y (pp x smpl), a (n), P, T (n x n), z (pp positions, 0-based), H (pp x pp), mu_e (n), S_e (n x n), GS_e (ne x n), D22 (ne x ne),
 * nu_e (ne): column-major; cdf: 0 the approximation of Mendell and Elston, 5 or 2 mvncdf (see log_mvncdf); lik (smpl) the log densities.  predicted: (a, P0) is the
 * normal prediction for period 1, else the state in period 0.  nseen (smpl), rows (pp x smpl):
 * with missing data, the number of variables observed in each period and their numbers (0-based, increasing), else NULL: a period uses its own
 * rows of Z and H, and one without observations is a prediction only.  lwork: dgesvd's workspace.  qmax: the largest number of skewness
 * dimensions the work space allows.  Returns 0; 1: Dynare leaves the filter (minus log likelihood = Inf); 2: the Python code has to run (a
 * matrix that is not finite, a routine that failed); 3: qmax is too small; 4: no memory; 5: as 1, two skewness dimensions in Octave's mvncdf. */
int pydyn_skewed_filter(int pp_, int smpl, int n_, int ne_, const double *Y, const double *a, const double *P0, const double *T, const int *z_,
                        const double *H, int predicted, const int *nseen, const int *rows, const double *mu_e, const double *S_e, const double *GS_e, const double *D22, const double *nu_e,
                        double kalman_tol, int rescale, double prune_tol, int cdf, int fast, void *gesvd_, int lwork, int qmax_, double *lik, int *qtop)
{
    const I PP = pp_, n = n_, ne = ne_, Q = qmax_;
    I pp = PP;                                                     /* the number of variables observed in the period */
    gesvd_t gesvd = (gesvd_t)gesvd_;
    double konst = -0.5 * (double)pp * log(2.0 * PI);
    const size_t need = (size_t)(12 * n * n + 6 * n * pp + 4 * pp * pp + 8 * n + 4 * pp + 7 * Q * n + 5 * Q * pp + 6 * Q * Q + Q * n + 12 * Q + lwork + 64);
    double *mem = (double *)malloc(need * sizeof(double)), *p = mem;
    if (!mem) return 4;
#define TAKE(name, count) double *name = p; p += (count)
    TAKE(mu, n); TAKE(m, n); TAKE(Sig, n * n); TAKE(Pp, n * n); TAKE(iP, n * n); TAKE(TS, n * n); TAKE(W, lwork + 4 * n * n + n);
    TAKE(PZ, n * pp); TAKE(K, n * pp); TAKE(ZP, pp * n); TAKE(Ko, n * pp); TAKE(Om, pp * pp); TAKE(C, pp * pp); TAKE(iO, pp * pp); TAKE(e, pp);
    TAKE(sd, pp); TAKE(he, pp);
    TAKE(G, Q * n); TAKE(GS, Q * n); TAKE(GST, Q * n); TAKE(A, Q * n); TAKE(Gn, Q * n); TAKE(st, Q * n); TAKE(Ks, Q * pp); TAKE(Kso, Q * pp);
    TAKE(KO, Q * pp); TAKE(to, Q * pp);
    TAKE(D, Q * Q); TAKE(Dn, Q * Q); TAKE(X1, Q * (Q > n ? Q : n)); TAKE(X2, Q * Q); TAKE(Dy, Q * Q); TAKE(Db, Q * Q);
    TAKE(nu, Q); TAKE(v, Q); TAKE(Ke, Q); TAKE(x, Q); TAKE(w, 4 * Q); TAKE(f, n);
    int ret = 0;
    int ord[64], z[64], row[64];
    if (pp > 64) { free(mem); return 2; }
    for (int i = 0; i < pp; i++) { z[i] = z_[i]; row[i] = i; }
    order_rows((int)pp, z, ord);
    I q = n;
    *qtop = (int)q;
    memcpy(mu, a, sizeof(double) * (size_t)n);
    memcpy(Sig, P0, sizeof(double) * (size_t)(n * n));
    memset(G, 0, sizeof(double) * (size_t)(q * n));
    memset(D, 0, sizeof(double) * (size_t)(q * q));
    for (I i = 0; i < n; i++) { nu[i] = 0.0; D[i + i * n] = 1.0; }
    for (int t = 0; t < smpl; t++) {
        I q2 = 0;
        if (t == 0 && predicted) {
            memcpy(m, a, sizeof(double) * (size_t)n);
            memcpy(Pp, P0, sizeof(double) * (size_t)(n * n));
            goto observations;
        }
        /* prediction */
        const I N = q + ne;
        if (N > Q) { ret = 3; goto end; }
        if (N > *qtop) *qtop = (int)N;
        mul(q, n, n, G, Sig, GS);
        mult(q, n, n, GS, T, GST);
        mul(n, n, 1, T, mu, m);
        for (I i = 0; i < n; i++) m[i] += mu_e[i];
        mul(n, n, n, T, Sig, TS);
        mult(n, n, n, TS, T, Pp);
        for (I i = 0; i < n * n; i++) Pp[i] += S_e[i];
        symmetrise(n, Pp);
        double chk = 0.0;
        for (I i = 0; i < n * n; i++) chk += Pp[i] * 0.0;
        for (I i = 0; i < q * q; i++) chk += D[i] * 0.0;
        if (chk != 0.0) { ret = 2; goto end; }                     /* NaN or Inf */
        memcpy(TS, Pp, sizeof(double) * (size_t)(n * n));
        if (pinv(gesvd, n, TS, iP, W, lwork)) { ret = 2; goto end; }
        mul(q, n, n, GST, iP, A);
        mul(ne, n, n, GS_e, iP, st);                               /* GS_eta*invSigma, ne x n */
        for (I j = 0; j < n; j++) {
            memcpy(Gn + j * N, A + j * q, sizeof(double) * (size_t)q);
            memcpy(Gn + j * N + q, st + j * ne, sizeof(double) * (size_t)ne);
        }
        if (fast) {                                                /* Delta + Gamma*Sigma*(Gamma - GST*iP*T)' */
            mul(q, n, n, A, T, X1);
            for (I i = 0; i < q * n; i++) X1[i] = G[i] - X1[i];
            add_lower(q, n, GS, X1, D);
            for (I j = 0; j < q; j++) for (I i = j; i < q; i++) Dn[i + j * N] = D[i + j * q];
        } else {
            mult(q, n, q, GS, G, X1);
            mult(q, n, q, A, GST, X2);
            for (I j = 0; j < q; j++) for (I i = 0; i < q; i++) Dn[i + j * N] = D[i + j * q] + X1[i + j * q] - X2[i + j * q];
        }
        mult(ne, n, ne, st, GS_e, X1);
        for (I j = 0; j < ne; j++) for (I i = 0; i < ne; i++) Dn[q + i + (q + j) * N] = D22[i + j * ne] - X1[i + j * ne];
        mult(q, n, ne, A, GS_e, X1);                            /* (-GST)*iP*GS_eta' is minus GST*iP*GS_eta' */
        for (I j = 0; j < ne; j++) for (I i = 0; i < q; i++) Dn[q + j + i * N] = Dn[i + (q + j) * N] = -X1[i + j * q];
        if (fast) {
            for (I j = q; j < N; j++) for (I i = q; i <= j; i++) Dn[i + j * N] = Dn[j + i * N] = 0.5 * (Dn[i + j * N] + Dn[j + i * N]);
            mirror(N, Dn);
        } else symmetrise(N, Dn);
        memcpy(v, nu, sizeof(double) * (size_t)q);
        memcpy(v + q, nu_e, sizeof(double) * (size_t)ne);
        /* csn_prune_distribution: st = Gamma*Sigma (also tmp of the likelihood step) */
        q2 = N;
        mul(N, n, n, Gn, Pp, st);
        if (prune_tol > 0) {
            int keep_all = 1;
            for (I i = 0; i < n; i++) f[i] = 1.0 / sqrt(fabs(Pp[i + i * n]));
            for (I i = 0; i < N; i++) {
                double d = 0.0, top = NAN;
                for (I l = 0; l < n; l++) d += st[i + l * N] * Gn[i + l * N];
                d = 1.0 / sqrt(fabs(Dn[i + i * N] + d));
                for (I j = 0; j < n; j++) {                        /* 0.5*(Gamma*Sigma + (Sigma*Gamma')') */
                    double s2 = fast ? st[i + j * N] : 0.0;
                    if (!fast) for (I l = 0; l < n; l++) s2 += Pp[j + l * n] * Gn[i + l * N];
                    top = fmax(top, fabs((d * (0.5 * (st[i + j * N] + s2))) * f[j]));
                }
                x[i] = top < prune_tol ? 0.0 : 1.0;
                if (x[i] == 0.0) keep_all = 0;
            }
            if (!keep_all) {
                q2 = 0;
                for (I i = 0; i < N; i++) if (x[i] != 0.0) q2++;
                I c = 0;
                for (I j = 0; j < n; j++) {
                    I o = 0;
                    for (I i = 0; i < N; i++) if (x[i] != 0.0) { st[c + o] = st[i + j * N]; Gn[c + o] = Gn[i + j * N]; o++; }
                    c += q2;
                }
                c = 0;
                for (I j = 0; j < N; j++) if (x[j] != 0.0) {
                    I o = 0;
                    for (I i = 0; i < N; i++) if (x[i] != 0.0) { Dn[c + o] = Dn[i + j * N]; o++; }
                    c += q2;
                }
                c = 0;
                for (I i = 0; i < N; i++) if (x[i] != 0.0) v[c++] = v[i];
            }
        }
observations:
        if (nseen && (nseen[t] != pp || pp < PP)) {                /* the rows of this period */
            pp = nseen[t];
            konst = -0.5 * (double)pp * log(2.0 * PI);
            for (I i = 0; i < pp; i++) { row[i] = rows[i + t * PP]; z[i] = z_[row[i]]; }
            order_rows((int)pp, z, ord);
        }
        if (pp == 0) {                                             /* nothing observed: the prediction is the state of knowledge */
            lik[t] = 0.0;
            memcpy(mu, m, sizeof(double) * (size_t)n);
            memcpy(Sig, Pp, sizeof(double) * (size_t)(n * n));
            q = q2;
            memcpy(G, Gn, sizeof(double) * (size_t)(q * n));
            memcpy(D, Dn, sizeof(double) * (size_t)(q * q));
            memcpy(nu, v, sizeof(double) * (size_t)q);
            continue;
        }
        /* the Gaussian part */
        for (I i = 0; i < pp; i++) {
            e[i] = Y[row[i] + t * PP] - m[z[i]];
            for (I j = 0; j < n; j++) { PZ[j + i * n] = Pp[j + z[i] * n]; ZP[i + j * pp] = Pp[z[i] + j * n]; }
            for (I j = 0; j < pp; j++) Om[j + i * pp] = Pp[z[j] + z[i] * n] + H[row[j] + row[i] * PP];
        }
        double rc = 0.0, det = 0.0, logdet;
        int plain = !rescale;
        for (I i = 0; i < pp * pp; i++) if (!isfinite(Om[i])) { ret = 2; goto end; }
#define IDR(M, X) (pp == 1 ? (rc = (M)[0] != 0.0 ? 1.0 : 0.0, det = (M)[0], (X)[0] = 1.0 / (M)[0], 1) : pydyn_ola_inv_det_rcond((int)pp, M, 1, 0, &rc, &det, X))
        if (plain) {
            const int r = IDR(Om, iO);
            if (rc < kalman_tol) plain = 0;
            else if (r != 1) { ret = 2; goto end; }
        }
        if (plain) logdet = log(det);
        else {
            int bad = 0;
            for (I i = 0; i < pp; i++) { bad |= Om[i + i * pp] < kalman_tol; sd[i] = sqrt(Om[i + i * pp]); }
            if (bad) { ret = 1; goto end; }
            for (I j = 0; j < pp; j++) for (I i = 0; i < pp; i++) C[i + j * pp] = Om[i + j * pp] / (sd[i] * sd[j]);
            for (I i = 0; i < pp * pp; i++) if (!isfinite(C[i])) { ret = 2; goto end; }
            const int r = IDR(C, iO);
            if (rc < kalman_tol) { ret = 1; goto end; }
            if (r != 1) { ret = 2; goto end; }
            double s2 = 0.0;
            for (I i = 0; i < pp; i++) s2 += log(sd[i]);
            logdet = log(det) + 2 * s2;
            for (I j = 0; j < pp; j++) for (I i = 0; i < pp; i++) iO[i + j * pp] = iO[i + j * pp] / (sd[i] * sd[j]);
        }
        mul(n, pp, pp, PZ, iO, K);
        mul(q2, n, pp, Gn, K, Ks);
        /* Delta_y and the covariance of the bottom distribution function */
        for (I k = 0; k < pp; k++) {
            memcpy(Kso + k * q2, Ks + ord[k] * q2, sizeof(double) * (size_t)q2);
            memcpy(to + k * q2, st + z[ord[k]] * q2, sizeof(double) * (size_t)q2);
            memcpy(Ko + k * n, K + ord[k] * n, sizeof(double) * (size_t)n);
        }
        mul(q2, pp, pp, Ks, Om, KO);
        if (fast) {                                                /* Delta + Gamma*Sigma*(Gamma - K_Skewed*Z)' */
            memcpy(X1, Gn, sizeof(double) * (size_t)(q2 * n));
            for (I k = 0; k < pp; k++) for (I i = 0; i < q2; i++) X1[i + z[k] * q2] -= Ks[i + k * q2];
            memcpy(Dy, Dn, sizeof(double) * (size_t)(q2 * q2));
            add_lower(q2, n, st, X1, Dy);
            memcpy(Db, Dy, sizeof(double) * (size_t)(q2 * q2));
            add_lower(q2, pp, KO, Ks, Db);
        } else {
            mult(q2, n, q2, st, Gn, X1);
            mult(q2, pp, q2, Kso, to, X2);
            for (I i = 0; i < q2 * q2; i++) Dy[i] = Dn[i] + X1[i] - X2[i];
            symmetrise(q2, Dy);
            mult(q2, pp, q2, KO, Ks, X1);
            for (I i = 0; i < q2 * q2; i++) Db[i] = Dy[i] + X1[i];
            symmetrise(q2, Db);
        }
        mul(q2, pp, 1, Ks, e, Ke);
        double top, bottom;
        for (I i = 0; i < q2; i++) x[i] = 0.0 - v[i];
        if ((ret = cdf ? log_mvncdf(q2, Db, x, cdf, &bottom) : log_cdf(q2, Db, x, fast, w, &bottom))) goto end;
        for (I i = 0; i < q2; i++) x[i] = Ke[i] - v[i];
        if ((ret = cdf ? log_mvncdf(q2, Dy, x, cdf, &top) : log_cdf(q2, Dy, x, fast, w, &top))) goto end;
        double quad = 0.0;
        for (I i = 0; i < pp; i++) he[i] = 0.5 * e[i];
        for (I j = 0; j < pp; j++) {
            double s2 = 0.0;
            for (I i = 0; i < pp; i++) s2 += he[i] * iO[i + j * pp];
            quad += s2 * e[j];
        }
        lik[t] = top - bottom + (konst - 0.5 * logdet - quad);
        /* update */
        mul(n, pp, 1, K, e, mu);
        for (I i = 0; i < n; i++) mu[i] = m[i] + mu[i];
        for (I k = 0; k < pp; k++) for (I j = 0; j < n; j++) ZP[k + j * pp] = Pp[z[ord[k]] + j * n];
        mul(n, pp, n, Ko, ZP, Sig);
        for (I i = 0; i < n * n; i++) Sig[i] = Pp[i] - Sig[i];
        symmetrise(n, Sig);
        q = q2;
        memcpy(G, Gn, sizeof(double) * (size_t)(q * n));
        memcpy(D, Dn, sizeof(double) * (size_t)(q * q));
        if (!fast) symmetrise(q, D);
        for (I i = 0; i < q; i++) nu[i] = v[i] - Ke[i];
    }
end:
    free(mem);
    return ret;
}
