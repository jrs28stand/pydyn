/* This file is part of pydyn.
 *
 * rcond, det and inv of a small dense matrix the way Octave 8.4 computes them (reference LAPACK 3.12): the C version of
 * pydyn/octave_la.py, operation for operation (see the header of that file for what is ported and the limits).  It must give
 * the same bits as the Python code (tests/test_octave_la.py, tests/test_ckernels.py).  Column-major work arrays;
 * compiled with -ffp-contract=off (no fused multiply-adds).
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
 * GNU General Public License (file LICENSE) for details.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define OLA_KMAX 32
#define SFMIN 2.2250738585072014e-308
#define EPSL 1.1102230246251565e-16
#define SMLNUM_TRS (SFMIN / (2 * EPSL))
#define A_(i, j) A[(i) + (size_t)(j) * lda]

static int idamax(int n, const double *x)
{
    double best = -1.0; int k = 0;
    for (int i = 0; i < n; i++) { double v = fabs(x[i]); if (v > best) { best = v; k = i; } }
    return k;
}

static double asum(int n, const double *x)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += fabs(x[i]);
    return s;
}

static void trsv(int n, const double *A, int lda, double *x, int upper, int trans, int unit)
{
    if (!trans) {
        if (upper) {
            for (int j = n - 1; j >= 0; j--)
                if (x[j] != 0) {
                    if (!unit) x[j] = x[j] / A_(j, j);
                    double t = x[j];
                    for (int i = j - 1; i >= 0; i--) x[i] = x[i] - t * A_(i, j);
                }
        } else {
            for (int j = 0; j < n; j++)
                if (x[j] != 0) {
                    if (!unit) x[j] = x[j] / A_(j, j);
                    double t = x[j];
                    for (int i = j + 1; i < n; i++) x[i] = x[i] - t * A_(i, j);
                }
        }
    } else {
        if (upper) {
            for (int j = 0; j < n; j++) {
                double t = x[j];
                for (int i = 0; i < j; i++) t = t - A_(i, j) * x[i];
                if (!unit) t = t / A_(j, j);
                x[j] = t;
            }
        } else {
            for (int j = n - 1; j >= 0; j--) {
                double t = x[j];
                for (int i = n - 1; i > j; i--) t = t - A_(i, j) * x[i];
                if (!unit) t = t / A_(j, j);
                x[j] = t;
            }
        }
    }
}

/* dlatrs, fast path.  cnorm: n entries, *have = 1 once filled.  Returns 0 when the careful branch would be needed. */
static int latrs_fast(int n, const double *A, int lda, double *x, int upper, int trans, int unit, double *cnorm, int *have)
{
    if (n == 0) return 1;
    if (!*have) {
        for (int j = 0; j < n; j++) cnorm[j] = upper ? asum(j, &A_(0, j)) : asum(n - 1 - j, &A_(j + 1, j));
        /* The bounds "grow" and "xbnd" below start from at least min(1, 1 / max |x|) and lose in each of the n steps at most the factor
         * min(1, |a_jj|) / (1 + cnorm(j)) (and once more at the end).  Where that factor is at least 1e-6 (n <= 32) and max |x| <= 1e50 they
         * stay far above smlnum = 1e-292: the answer is known without the 2 n divisions of every solve (*have = 2). */
        double lo = 1.0, hi = 0.0;
        int num = 1;
        for (int j = 0; j < n; j++) {
            double d = fabs(A_(j, j));
            num = num && d >= 0.0 && cnorm[j] >= 0.0;                /* (no NaN) */
            if (d < lo) lo = d;
            if (cnorm[j] > hi) hi = cnorm[j];
        }
        *have = num && n <= OLA_KMAX && lo >= 1e-6 * (1.0 + hi) ? 2 : 1;
    }
    double xbnd = fabs(x[idamax(n, x)]);
    if (*have > 1 && xbnd <= 1e50) { trsv(n, A, lda, x, upper, trans, unit); return 1; }
    double tmax = cnorm[idamax(n, cnorm)];
    if (tmax > 1.0 / SMLNUM_TRS) return 0;
    double smlnum = SMLNUM_TRS, grow;
    int ok = 1;
    if (!trans) {
        if (!unit) {
            grow = 1.0 / fmax(xbnd, smlnum);
            xbnd = grow;
            for (int jj = 0; jj < n; jj++) {
                int j = upper ? n - 1 - jj : jj;
                if (grow <= smlnum) { ok = 0; break; }
                double tjj = fabs(A_(j, j));
                double m1 = tjj < 1.0 ? tjj : 1.0;
                double c1 = m1 * grow;
                xbnd = xbnd < c1 ? xbnd : c1;
                if (tjj + cnorm[j] >= smlnum) grow = grow * (tjj / (tjj + cnorm[j]));
                else grow = 0.0;
            }
            if (ok) grow = xbnd;
        } else {
            double g0 = 1.0 / fmax(xbnd, smlnum);
            grow = g0 < 1.0 ? g0 : 1.0;
            for (int jj = 0; jj < n; jj++) {
                int j = upper ? n - 1 - jj : jj;
                if (grow <= smlnum) { ok = 0; break; }
                grow = grow * (1.0 / (1.0 + cnorm[j]));
            }
        }
    } else {
        if (!unit) {
            grow = 1.0 / fmax(xbnd, smlnum);
            xbnd = grow;
            for (int jj = 0; jj < n; jj++) {
                int j = upper ? jj : n - 1 - jj;
                if (grow <= smlnum) { ok = 0; break; }
                double xj = 1.0 + cnorm[j];
                double q = xbnd / xj;
                grow = grow < q ? grow : q;
                double tjj = fabs(A_(j, j));
                if (xj > tjj) xbnd = xbnd * (tjj / xj);
            }
            if (ok) grow = grow < xbnd ? grow : xbnd;
        } else {
            double g0 = 1.0 / fmax(xbnd, smlnum);
            grow = g0 < 1.0 ? g0 : 1.0;
            for (int jj = 0; jj < n; jj++) {
                int j = upper ? jj : n - 1 - jj;
                if (grow <= smlnum) { ok = 0; break; }
                grow = grow / (1.0 + cnorm[j]);
            }
        }
    }
    if (!(ok && grow > smlnum)) return 0;
    trsv(n, A, lda, x, upper, trans, unit);
    return 1;
}

/* Operator for dlacn2: solves with the triangular factors.  kind 0: LU (dgecon), 1: upper triangular (dtrcon),
 * 2: Cholesky upper (dpocon 'U'), 3: Cholesky lower (dpocon 'L'). */
typedef struct { int n, lda, kind; const double *A; double cl[OLA_KMAX], cu[OLA_KMAX]; int hl, hu; } Op;

static int apply(Op *o, double *x, int transposed)
{
    int n = o->n, lda = o->lda; const double *A = o->A;
    switch (o->kind) {
    case 0:
        if (!transposed) {
            if (!latrs_fast(n, A, lda, x, 0, 0, 1, o->cl, &o->hl)) return 0;
            return latrs_fast(n, A, lda, x, 1, 0, 0, o->cu, &o->hu);
        }
        if (!latrs_fast(n, A, lda, x, 1, 1, 0, o->cu, &o->hu)) return 0;
        return latrs_fast(n, A, lda, x, 0, 1, 1, o->cl, &o->hl);
    case 1:
        return latrs_fast(n, A, lda, x, 1, transposed, 0, o->cu, &o->hu);
    case 2:
        if (!latrs_fast(n, A, lda, x, 1, 1, 0, o->cu, &o->hu)) return 0;
        return latrs_fast(n, A, lda, x, 1, 0, 0, o->cu, &o->hu);
    default:
        if (!latrs_fast(n, A, lda, x, 0, 0, 0, o->cl, &o->hl)) return 0;
        return latrs_fast(n, A, lda, x, 0, 1, 0, o->cl, &o->hl);
    }
}

/* dlacn2; returns 0 when a solve needs the careful dlatrs branch, else 1 with the estimate in *est */
static int lacn2(Op *o, double *est_out)
{
    int n = o->n;
    double x[OLA_KMAX]; int isgn[OLA_KMAX];
    for (int i = 0; i < n; i++) x[i] = 1.0 / n;
    if (!apply(o, x, 0)) return 0;
    if (n == 1) { *est_out = fabs(x[0]); return 1; }
    double est = asum(n, x);
    for (int i = 0; i < n; i++) { isgn[i] = x[i] >= 0 ? 1 : -1; x[i] = (double)isgn[i]; }
    if (!apply(o, x, 1)) return 0;
    int j = idamax(n, x), it = 2;
    for (;;) {
        for (int i = 0; i < n; i++) x[i] = 0.0;
        x[j] = 1.0;
        if (!apply(o, x, 0)) return 0;
        double estold = est;
        est = asum(n, x);
        int same = 1;
        for (int i = 0; i < n; i++) if ((x[i] >= 0 ? 1 : -1) != isgn[i]) { same = 0; break; }
        if (same || est <= estold) break;
        for (int i = 0; i < n; i++) { isgn[i] = x[i] >= 0 ? 1 : -1; x[i] = (double)isgn[i]; }
        if (!apply(o, x, 1)) return 0;
        int jlast = j;
        j = idamax(n, x);
        if ((x[jlast] != fabs(x[j])) && it < 5) { it++; continue; }
        break;
    }
    double alt = 1.0;
    for (int i = 0; i < n; i++) { x[i] = alt * (1.0 + (double)i / (double)(n - 1)); alt = -alt; }
    if (!apply(o, x, 0)) return 0;
    double temp = 2.0 * (asum(n, x) / (double)(3 * n));
    if (temp > est) est = temp;
    *est_out = est;
    return 1;
}

static double norm1m(int n, const double *A, int lda)
{
    double r = 0.0;
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int i = 0; i < n; i++) s += fabs(A_(i, j));
        if (isnan(s)) return s;
        if (s > r) r = s;
    }
    return r;
}

/* ---- LU route ---- */
static int getrf2(int m, int n, double *A, int lda, int *ip)
{
    if (m == 1) { ip[0] = 0; return A_(0, 0) == 0; }
    if (n == 1) {
        int i = idamax(m, A);
        ip[0] = i;
        if (A[i] != 0) {
            if (i != 0) { double t = A[0]; A[0] = A[i]; A[i] = t; }
            if (fabs(A[0]) >= SFMIN) { double r = 1.0 / A[0]; for (int q = 1; q < m; q++) A[q] = A[q] * r; }
            else for (int q = 1; q < m; q++) A[q] = A[q] / A[0];
            return 0;
        }
        return 1;
    }
    int mn = m < n ? m : n, n1 = mn / 2, n2 = n - n1;
    int info = getrf2(m, n1, A, lda, ip);
    for (int k = 0; k < n1; k++) {
        int p = ip[k];
        if (p != k) for (int c = n1; c < n; c++) { double t = A_(k, c); A_(k, c) = A_(p, c); A_(p, c) = t; }
    }
    for (int j = 0; j < n2; j++)
        for (int k = 0; k < n1; k++) {
            double b = A_(k, n1 + j);
            if (b != 0) for (int i = k + 1; i < n1; i++) A_(i, n1 + j) = A_(i, n1 + j) - b * A_(i, k);
        }
    for (int j = 0; j < n2; j++)
        for (int l = 0; l < n1; l++) {
            double t = -A_(l, n1 + j);
            for (int i = n1; i < m; i++) A_(i, n1 + j) = A_(i, n1 + j) + t * A_(i, l);
        }
    int i2 = getrf2(m - n1, n2, &A_(n1, n1), lda, ip + n1);
    if (info == 0 && i2 > 0) info = i2 + n1;
    for (int k = n1; k < mn; k++) ip[k] += n1;
    for (int k = n1; k < mn; k++) {
        int p = ip[k];
        if (p != k) for (int c = 0; c < n1; c++) { double t = A_(k, c); A_(k, c) = A_(p, c); A_(p, c) = t; }
    }
    return info;
}

static void trti2_upper(int n, double *A, int lda)
{
    for (int j = 0; j < n; j++) {
        A_(j, j) = 1.0 / A_(j, j);
        double ajj = -A_(j, j);
        if (j > 0) {
            for (int c = 0; c < j; c++)
                if (A_(c, j) != 0) {
                    double t = A_(c, j);
                    for (int i = 0; i < c; i++) A_(i, j) = A_(i, j) + t * A_(i, c);
                    A_(c, j) = A_(c, j) * A_(c, c);
                }
            for (int i = 0; i < j; i++) A_(i, j) = A_(i, j) * ajj;
        }
    }
}

static int getri(int n, double *A, int lda, const int *ip)
{
    for (int i = 0; i < n; i++) if (A_(i, i) == 0) return i + 1;
    trti2_upper(n, A, lda);
    double work[OLA_KMAX];
    for (int j = n - 1; j >= 0; j--) {
        for (int i = j + 1; i < n; i++) { work[i] = A_(i, j); A_(i, j) = 0.0; }
        if (j < n - 1)
            for (int l = j + 1; l < n; l++) {
                double t = -work[l];
                for (int i = 0; i < n; i++) A_(i, j) = A_(i, j) + t * A_(i, l);
            }
    }
    for (int j = n - 2; j >= 0; j--) {
        int p = ip[j];
        if (p != j) for (int i = 0; i < n; i++) { double t = A_(i, j); A_(i, j) = A_(i, p); A_(i, p) = t; }
    }
    return 0;
}

/* ---- Cholesky route ---- */
static int potrf2_upper(int n, double *A, int lda)
{
    if (n == 1) {
        double a = A[0];
        if (a <= 0 || a != a) return 1;
        A[0] = sqrt(a);
        return 0;
    }
    int n1 = n / 2, n2 = n - n1;
    int i1 = potrf2_upper(n1, A, lda);
    if (i1) return i1;
    for (int j = 0; j < n2; j++)
        for (int i = 0; i < n1; i++) {
            double t = A_(i, n1 + j);
            for (int k = 0; k < i; k++) t = t - A_(k, i) * A_(k, n1 + j);
            A_(i, n1 + j) = t / A_(i, i);
        }
    for (int j = 0; j < n2; j++)
        for (int i = 0; i <= j; i++) {
            double t = 0.0;
            for (int l = 0; l < n1; l++) t = t + A_(l, n1 + i) * A_(l, n1 + j);
            A_(n1 + i, n1 + j) = -t + A_(n1 + i, n1 + j);
        }
    int i2 = potrf2_upper(n2, &A_(n1, n1), lda);
    return i2 ? i2 + n1 : 0;
}

static int potrf2_lower(int n, double *A, int lda)
{
    if (n == 1) {
        double a = A[0];
        if (a <= 0 || a != a) return 1;
        A[0] = sqrt(a);
        return 0;
    }
    int n1 = n / 2, n2 = n - n1;
    int i1 = potrf2_lower(n1, A, lda);
    if (i1) return i1;
    for (int k = 0; k < n1; k++) {
        double t = 1.0 / A_(k, k);
        for (int i = n1; i < n; i++) A_(i, k) = t * A_(i, k);
        for (int j = k + 1; j < n1; j++)
            if (A_(j, k) != 0) for (int i = n1; i < n; i++) A_(i, j) = A_(i, j) - A_(j, k) * A_(i, k);
    }
    for (int j = 0; j < n2; j++)
        for (int l = 0; l < n1; l++)
            if (A_(n1 + j, l) != 0) {
                double t = -A_(n1 + j, l);
                for (int i = n1 + j; i < n; i++) A_(i, n1 + j) = A_(i, n1 + j) + t * A_(i, l);
            }
    int i2 = potrf2_lower(n2, &A_(n1, n1), lda);
    return i2 ? i2 + n1 : 0;
}

static void potri_upper(int n, double *A, int lda)
{
    trti2_upper(n, A, lda);
    for (int i = 0; i < n; i++) {
        double aii = A_(i, i);
        if (i < n - 1) {
            double s = 0.0;
            for (int l = i; l < n; l++) s = s + A_(i, l) * A_(i, l);
            A_(i, i) = s;
            if (i > 0) {
                for (int q = 0; q < i; q++) A_(q, i) = A_(q, i) * aii;
                for (int l = i + 1; l < n; l++) {
                    double t = A_(i, l);
                    for (int q = 0; q < i; q++) A_(q, i) = A_(q, i) + t * A_(q, l);
                }
            }
        } else {
            for (int q = 0; q <= i; q++) A_(q, i) = A_(q, i) * aii;
        }
    }
}

/* ---- classification and driver ---- */
enum { T_UPPER = 0, T_HERM = 1, T_FULL = 2 };

static int classify(int n, const double *A, int lda)
{
    int upper = 1, lower = 1, herm = 1;
    for (int j = 0; j < n; j++) {
        double d = A_(j, j);
        upper = upper && d != 0; lower = lower && d != 0; herm = herm && d > 0;
    }
    for (int j = 0; j < n; j++) {
        if (!(upper || lower || herm)) break;
        for (int i = 0; i < j; i++) {
            double aij = A_(i, j), aji = A_(j, i);
            lower = lower && aij == 0;
            upper = upper && aji == 0;
            herm = herm && (aij == aji && aij * aij < A_(i, i) * A_(j, j));
        }
    }
    if (upper) return T_UPPER;
    if (herm) return T_HERM;
    return T_FULL;                       /* a lower triangular matrix that is not diagonal counts as full (see octave_la.py) */
}

static double rcond_exact(int n, const double *F, const double *iF)
{
    return 1.0 / (norm1m(n, F, n) * norm1m(n, iF, n));
}

/* LU route: rc, det and (when want_inv) the inverse in iF (column-major). Returns 0 when singular (rc = det = 0). */
static int lu_all(int n, const double *F, double anorm, int want_inv, double *rc, double *det, double *iF)
{
    double LU[OLA_KMAX * OLA_KMAX]; int ip[OLA_KMAX];
    memcpy(LU, F, sizeof(double) * n * n);
    int info = getrf2(n, n, LU, n, ip);
    if (info != 0) { *rc = 0.0; *det = 0.0; return 0; }
    double d = 1.0;
    for (int i = 0; i < n; i++) { double c = LU[i + (size_t)i * n]; d = d * (ip[i] != i ? -c : c); }
    *det = d;
    Op o; o.n = n; o.lda = n; o.kind = 0; o.A = LU; o.hl = o.hu = 0;
    double est;
    int fast = lacn2(&o, &est);
    double *X = iF;
    double tmp[OLA_KMAX * OLA_KMAX];
    if (!fast || want_inv) {
        if (!want_inv) X = tmp;
        memcpy(X, LU, sizeof(double) * n * n);
        getri(n, X, n, ip);
    }
    if (fast) *rc = est == 0 ? 0.0 : (1.0 / est) / anorm;
    else *rc = rcond_exact(n, F, X);
    return 1;
}

/* rcond, det and inv of F (n x n, column-major, finite).  shared_type: rcond/det/inv of one variable (see octave_la.py).
 * Returns 1 when iF is set (want_inv), else 0 (Inf inverse: rc == 0).  n <= OLA_KMAX. */
int pydyn_ola_inv_det_rcond(int n, const double *F, int want_inv, int shared_type, double *rc_out, double *det_out, double *iF)
{
    int typ = classify(n, F, n);
    double anorm = norm1m(n, F, n);
    double rc = 0.0, det = 0.0; int have_rc = 0, have_inv = 0;
    double buf[OLA_KMAX * OLA_KMAX];
    if (typ == T_UPPER) {
        det = 1.0;
        for (int i = 0; i < n; i++) det = det * F[i + (size_t)i * n];
        double U[OLA_KMAX * OLA_KMAX], iU[OLA_KMAX * OLA_KMAX];
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) U[i + (size_t)j * n] = i <= j ? F[i + (size_t)j * n] : 0.0;
        memcpy(iU, U, sizeof(double) * n * n);
        trti2_upper(n, iU, n);
        Op o; o.n = n; o.lda = n; o.kind = 1; o.A = U; o.hl = o.hu = 0;
        double est;
        if (lacn2(&o, &est)) rc = est == 0 ? 0.0 : (1.0 / anorm) / est;
        else rc = rcond_exact(n, U, iU);
        if (want_inv) for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) iF[i + (size_t)j * n] = i <= j ? iU[i + (size_t)j * n] : 0.0;
        *rc_out = rc; *det_out = det;
        return want_inv && rc != 0.0;
    }
    int lower_failed = 0;
    if (typ == T_HERM) {
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) buf[i + (size_t)j * n] = i >= j ? F[i + (size_t)j * n] : 0.0;
        if (potrf2_lower(n, buf, n) == 0) {
            det = 1.0;
            for (int i = 0; i < n; i++) det = det * buf[i + (size_t)i * n];
            det = det * det;
            Op o; o.n = n; o.lda = n; o.kind = 3; o.A = buf; o.hl = o.hu = 0;
            double est;
            if (lacn2(&o, &est)) rc = est == 0 ? 0.0 : (1.0 / est) / anorm;
            else {                                           /* careful dlatrs branch: exact condition number */
                double V[OLA_KMAX * OLA_KMAX];
                for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) V[i + (size_t)j * n] = i <= j ? F[i + (size_t)j * n] : 0.0;
                rc = 0.0;
                if (potrf2_upper(n, V, n) == 0) {
                    potri_upper(n, V, n);
                    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) if (i > j) V[i + (size_t)j * n] = V[j + (size_t)i * n];
                    rc = rcond_exact(n, F, V);
                }
            }
            have_rc = 1;
        } else lower_failed = 1;
        if (want_inv && !(shared_type && lower_failed)) {
            double *U = iF;
            for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) U[i + (size_t)j * n] = i <= j ? F[i + (size_t)j * n] : 0.0;
            if (potrf2_upper(n, U, n) == 0) {
                potri_upper(n, U, n);
                /* triu(X) + triu(X, 1)': a sum with zeros, so a -0 becomes +0 as in the Python code */
                for (int j = 0; j < n; j++) for (int i = 0; i <= j; i++) { double x = U[i + (size_t)j * n] + 0.0; U[i + (size_t)j * n] = x; U[j + (size_t)i * n] = x; }
                have_inv = 1;
            }
        }
    }
    if (!have_rc || (want_inv && !have_inv)) {
        double rc2, det2;
        int ok = lu_all(n, F, anorm, want_inv && !have_inv, &rc2, &det2, iF);
        (void)ok;
        if (!have_rc) { rc = rc2; det = det2; }
    }
    *rc_out = rc; *det_out = det;
    return want_inv && rc != 0.0;
}

/* The same for Python (octave_la.inv_det_rcond): F and iF row-major.  Returns 1 when the result is that of the Python code (iF set when
 * want_inv), 2 when the matrix is singular for Octave (rc, det as Python gives them, no inverse), 0 when the Python code has to run:
 * order 0 or above OLA_KMAX, a triangular matrix with rcond 0, an overflow or NaN on the way (Python's max/min treat NaN
 * differently from fmax). */
int pydyn_ola_idr(int n, const double *F, int want_inv, int shared_type, double *rc, double *det, double *iF)
{
    if (n < 1 || n > OLA_KMAX) return 0;
    double Fc[OLA_KMAX * OLA_KMAX], X[OLA_KMAX * OLA_KMAX];
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        double v = F[(size_t)i * n + j];
        if (!isfinite(v)) return 0;
        Fc[i + (size_t)j * n] = v;
    }
    int r = pydyn_ola_inv_det_rcond(n, Fc, want_inv, shared_type, rc, det, X);
    if (!isfinite(*rc) || isnan(*det)) return 0;
    if (*rc == 0.0) return (classify(n, Fc, n) == T_UPPER || !want_inv) ? 0 : 2;
    if (want_inv) {
        if (!r) return 0;
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            double v = X[i + (size_t)j * n];
            if (!isfinite(v)) return 0;
            iF[(size_t)i * n + j] = v;
        }
    }
    return 1;
}

/* ---------------------------------------------------------------------------------------------
 * The back substitution of lyapunov_symm.m (Dynare 7.2, method 0) on the stationary block: T (n x n, real Schur form)
 * and B = U2'*b*U2, both column-major; x (n x n) receives the solution before the final U2*x*U2'.  Every product is
 * Octave's (xgemm: a 1 x 1 operand is a scalar, elementwise; otherwise ddot/dgemv sums from 0 in index order) and every
 * q \ rhs is Octave's Matrix::solve: matrix-type probe, dtrtrs (triangular), dpotrf/dpotrs 'L' (symmetric with positive
 * diagonal, LU when it fails), dgetrf/dgetrs.  The LAPACK routines are those of the reference library Octave links
 * (pointers set by pydyn_lyap_set_lapack).  Returns 0, or 1 when the solve needs Octave's least-squares fallback
 * (an exact zero pivot): the caller then reruns the loop in Python.  Translation of matlab/matrix_solver/lyapunov_symm.m,
 * Copyright (C) 2006-2026 Dynare Team, GPL-3.0-or-later. */
typedef void (*trtrs_t)(const char *, const char *, const char *, const int *, const int *, const double *, const int *,
                        double *, const int *, int *, size_t, size_t, size_t);
typedef void (*getrf_r)(const int *, const int *, double *, const int *, int *, int *);
typedef void (*getrs_r)(const char *, const int *, const int *, const double *, const int *, const int *, double *,
                        const int *, int *, size_t);
typedef void (*potrf_r)(const char *, const int *, double *, const int *, int *, size_t);
typedef void (*potrs_r)(const char *, const int *, const int *, const double *, const int *, double *, const int *, int *,
                        size_t);
static trtrs_t r_trtrs; static getrf_r r_getrf; static getrs_r r_getrs; static potrf_r r_potrf; static potrs_r r_potrs;

void pydyn_lyap_set_lapack(void *trtrs, void *getrf, void *getrs, void *potrf, void *potrs)
{
    r_trtrs = (trtrs_t)trtrs; r_getrf = (getrf_r)getrf; r_getrs = (getrs_r)getrs; r_potrf = (potrf_r)potrf;
    r_potrs = (potrs_r)potrs;
}

/* Octave's q \ b for a square column-major q (m x m, overwritten) and one right-hand side b (overwritten by x). */
static int oct_solve1(int m, double *q, double *b, double *w, int *piv)
{
    int upper = 1, lower = 1, herm = 1, one = 1, info = 0;
    for (int j = 0; j < m; j++) {
        double d = q[j + (size_t)j * m];
        upper = upper && d != 0; lower = lower && d != 0; herm = herm && d > 0;
    }
    for (int j = 0; j < m && (upper || lower || herm); j++)
        for (int i = 0; i < j; i++) {
            double aij = q[i + (size_t)j * m], aji = q[j + (size_t)i * m];
            lower = lower && aij == 0; upper = upper && aji == 0;
            herm = herm && aij == aji && aij * aij < q[i + (size_t)i * m] * q[j + (size_t)j * m];
        }
    if (upper || lower) {
        r_trtrs(upper ? "U" : "L", "N", "N", &m, &one, q, &m, b, &m, &info, 1, 1, 1);
        return 0;
    }
    if (herm) {
        memcpy(w, q, sizeof(double) * (size_t)m * m);
        r_potrf("L", &m, w, &m, &info, 1);
        if (info == 0) { r_potrs("L", &m, &one, w, &m, b, &m, &info, 1); return 0; }
    }
    r_getrf(&m, &m, q, &m, piv, &info);
    if (info != 0) return 1;
    r_getrs("N", &m, &one, q, &m, piv, b, &m, &info, 1);
    return 0;
}

/* y (rows r0..r0+nr-1 of the result) = M * v where M is nr x nc (column-major with leading dimension ld, origin M) and v
 * has nc elements, as Octave's xgemm: nc == 1 and a 1 x 1 v is a scalar product (elementwise); else sums from 0. */
static void oct_mv(int nr, int nc, const double *M, int ld, const double *v, int vinc, double *y)
{
    if (nc == 1) { for (int r = 0; r < nr; r++) y[r] = M[r] * v[0]; return; }
    for (int r = 0; r < nr; r++) y[r] = 0.0;
    for (int c = 0; c < nc; c++) {
        double t = v[(size_t)c * vinc];
        for (int r = 0; r < nr; r++) y[r] = y[r] + t * M[r + (size_t)c * ld];
    }
}

int pydyn_lyap_loop(int n, const double *T, const double *B, double *x, double cthr)
{
#define TT(i, j) T[(i) + (size_t)(j) * n]
#define BB(i, j) B[(i) + (size_t)(j) * n]
#define XX(i, j) x[(i) + (size_t)(j) * n]
    size_t m2 = (size_t)2 * n;
    double *v1 = (double *)malloc(sizeof(double) * (6 * m2 + 2 * m2 * m2 + 4));
    double *v2 = v1 + m2, *v3 = v2 + m2, *rhs = v3 + m2, *wrow = rhs + m2, *c1 = wrow + m2, *q = c1 + m2,
           *w = q + m2 * m2;
    int *piv = (int *)malloc(sizeof(int) * (m2 + 1));
    int status = 0;
    for (size_t k = 0; k < (size_t)n * n; k++) x[k] = 0.0;
    int i = n;                                       /* 1-based, as the m-file */
    while (i >= 2) {
        if (fabs(TT(i - 1, i - 2)) < cthr) {
            if (i == n) { for (int r = 0; r < i; r++) rhs[r] = 0.0; }
            else {
                int k = n - i;
                /* v1 = x(:, i+1:end) * T(i, i+1:end)' (n x 1) */
                oct_mv(n, k, &XX(0, i), n, &TT(i - 1, i), n, v1);
                /* v2 = T(1:i, :) * v1 */
                oct_mv(i, n, T, n, v1, 1, v2);
                /* v3 = (T(i,i) * T(1:i, i+1:end)) * x(i+1:end, i) */
                for (int c = 0; c < k; c++) for (int r = 0; r < i; r++) w[r + (size_t)c * i] = TT(i - 1, i - 1) * TT(r, i + c);
                oct_mv(i, k, w, i, &XX(i, i - 1), 1, v3);
                for (int r = 0; r < i; r++) rhs[r] = v2[r] + v3[r];
            }
            for (int r = 0; r < i; r++) rhs[r] = BB(r, i - 1) + rhs[r];
            for (int c = 0; c < i; c++) for (int r = 0; r < i; r++)
                q[r + (size_t)c * i] = (r == c ? 1.0 : 0.0) - TT(r, c) * TT(i - 1, i - 1);
            if (oct_solve1(i, q, rhs, w, piv)) { status = 1; goto done; }
            for (int r = 0; r < i; r++) XX(r, i - 1) = rhs[r];
            for (int c = 0; c < i - 1; c++) XX(i - 1, c) = XX(c, i - 1);
            i -= 1;
        } else {
            if (i == n) { for (int r = 0; r < i; r++) { rhs[r] = 0.0; c1[r] = 0.0; } }
            else {
                int k = n - i;
                /* c = T(1:i,:)*(x(:,i+1:end)*T(i,i+1:end)') + T(i,i)*T(1:i,i+1:end)*x(i+1:end,i)
                       + T(i,i-1)*T(1:i,i+1:end)*x(i+1:end,i-1) */
                oct_mv(n, k, &XX(0, i), n, &TT(i - 1, i), n, v1);
                oct_mv(i, n, T, n, v1, 1, v2);
                for (int c = 0; c < k; c++) for (int r = 0; r < i; r++) w[r + (size_t)c * i] = TT(i - 1, i - 1) * TT(r, i + c);
                oct_mv(i, k, w, i, &XX(i, i - 1), 1, v3);
                for (int r = 0; r < i; r++) rhs[r] = v2[r] + v3[r];
                for (int c = 0; c < k; c++) for (int r = 0; r < i; r++) w[r + (size_t)c * i] = TT(i - 1, i - 2) * TT(r, i + c);
                oct_mv(i, k, w, i, &XX(i, i - 2), 1, v3);
                for (int r = 0; r < i; r++) rhs[r] = rhs[r] + v3[r];
                /* c1 = T(1:i,:)*(x(:,i+1:end)*T(i-1,i+1:end)') + T(i-1,i-1)*T(1:i,i+1:end)*x(i+1:end,i-1)
                        + T(i-1,i)*T(1:i,i+1:end)*x(i+1:end,i) */
                oct_mv(n, k, &XX(0, i), n, &TT(i - 2, i), n, v1);
                oct_mv(i, n, T, n, v1, 1, v2);
                for (int c = 0; c < k; c++) for (int r = 0; r < i; r++) w[r + (size_t)c * i] = TT(i - 2, i - 2) * TT(r, i + c);
                oct_mv(i, k, w, i, &XX(i, i - 2), 1, v3);
                for (int r = 0; r < i; r++) c1[r] = v2[r] + v3[r];
                for (int c = 0; c < k; c++) for (int r = 0; r < i; r++) w[r + (size_t)c * i] = TT(i - 2, i - 1) * TT(r, i + c);
                oct_mv(i, k, w, i, &XX(i, i - 1), 1, v3);
                for (int r = 0; r < i; r++) c1[r] = c1[r] + v3[r];
            }
            int m = 2 * i;
            for (int r = 0; r < i; r++) { wrow[r] = BB(r, i - 1) + rhs[r]; wrow[i + r] = BB(r, i - 2) + c1[r]; }
            for (int c = 0; c < i; c++) for (int r = 0; r < i; r++) {
                double t = TT(r, c);
                q[r + (size_t)c * m] = (r == c ? 1.0 : 0.0) - t * TT(i - 1, i - 1);
                q[r + (size_t)(c + i) * m] = (-t) * TT(i - 1, i - 2);
                q[(r + i) + (size_t)c * m] = (-t) * TT(i - 2, i - 1);
                q[(r + i) + (size_t)(c + i) * m] = (r == c ? 1.0 : 0.0) - t * TT(i - 2, i - 2);
            }
            if (oct_solve1(m, q, wrow, w, piv)) { status = 1; goto done; }
            for (int r = 0; r < i; r++) { XX(r, i - 1) = wrow[r]; XX(r, i - 2) = wrow[i + r]; }
            for (int c = 0; c < i - 1; c++) XX(i - 1, c) = XX(c, i - 1);
            for (int c = 0; c < i - 2; c++) XX(i - 2, c) = XX(c, i - 2);
            i -= 2;
        }
    }
    if (i == 1) {
        /* c = T(1,:)*(x(:,2:end)*T(1,2:end)') + T(1,1)*T(1,2:end)*x(2:end,1) */
        double c;
        if (n == 1) c = 0.0;
        else {
            int k = n - 1;
            oct_mv(n, k, &XX(0, 1), n, &TT(0, 1), n, v1);
            double s = 0.0;                          /* T(1,:) * v1: ddot (n >= 2) */
            for (int r = 0; r < n; r++) s = s + TT(0, r) * v1[r];
            double s2;
            if (k == 1) s2 = (TT(0, 0) * TT(0, 1)) * XX(1, 0);
            else { s2 = 0.0; for (int r = 0; r < k; r++) s2 = s2 + (TT(0, 0) * TT(0, 1 + r)) * XX(1 + r, 0); }
            c = s + s2;
        }
        XX(0, 0) = (BB(0, 0) + c) / (1 - TT(0, 0) * TT(0, 0));
    }
done:
    free(v1); free(piv);
    return status;
#undef TT
#undef BB
#undef XX
}

/* ---------------------------------------------------------------------------------------------------------------------
 * reflapack.mldivide and reflapack.rcond of a square matrix (Octave's mldivide, with a transposed A or not, and rcond) in one call: Octave's matrix type
 * probe, then the routines of the reference LAPACK (pointers set by pydyn_oct_set_lapack and pydyn_lyap_set_lapack) with the arguments
 * the Python code passes.  A: n x n, strides in bytes; typ: -1 to probe, else S_* below; X: n x nrhs, column-major, the right-hand side on
 * entry and the solution on return (NULL: rcond only).  rc[0..1]: the condition estimates Octave warns about; the return value is their
 * number (0, 1 or 2), or -1 when dgetrf finds a zero pivot (least squares in Octave: X is then unchanged). */
typedef void (*gecon_r)(const char *, const int *, const double *, const int *, const double *, double *, double *, int *, int *, size_t);
typedef void (*pocon_r)(const char *, const int *, const double *, const int *, const double *, double *, double *, int *, int *, size_t);
typedef void (*trcon_r)(const char *, const char *, const char *, const int *, const double *, const int *, double *, double *, int *,
                        int *, size_t, size_t, size_t);
static gecon_r r_gecon; static pocon_r r_pocon; static trcon_r r_trcon;

#define LU_NB 64                          /* ilaenv's block size for dgetrf */
static getrf_r r_getrf2;

void pydyn_oct_set_lapack(void *gecon, void *pocon, void *trcon, void *getrf2_)
{
    r_getrf2 = (getrf_r)getrf2_;
    r_gecon = (gecon_r)gecon; r_pocon = (pocon_r)pocon; r_trcon = (trcon_r)trcon;
}

enum { S_UPPER = 0, S_LOWER = 1, S_HERM = 2, S_FULL = 3 };

static int oct_type(int n, const double *A)
{
    int nz = 1, herm = 1, lz = 1, uz = 1;
    for (int j = 0; j < n; j++) { double d = A[j + (size_t)j * n]; nz = nz && d != 0; herm = herm && d > 0; }
    if (!nz && !herm) return S_FULL;
    for (int j = 0; j < n && (herm || (nz && (lz || uz))); j++)
        for (int i = 0; i < j; i++) {
            double aij = A[i + (size_t)j * n], aji = A[j + (size_t)i * n];
            uz = uz && aij == 0; lz = lz && aji == 0;
            herm = herm && aij == aji && aij * aij < A[i + (size_t)i * n] * A[j + (size_t)j * n];
        }
    if (nz && lz) return S_UPPER;
    if (nz && uz) return S_LOWER;
    return herm ? S_HERM : S_FULL;
}

static double oct_norm1(int n, const double *A)             /* the first non-finite column sum, else the largest */
{
    double r = 0.0;
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int i = 0; i < n; i++) s += fabs(A[i + (size_t)j * n]);
        if (!isfinite(s)) return s;
        if (s > r) r = s;
    }
    return r;
}

/* C -= A B as the reference dgemm: every element takes its products in the order of the inner index.  A: m x k, B: k x n, column-major.
 * Tiles of 8 rows and 6 columns stay in registers while the inner index runs; the order for one element does not change. */
typedef double gv8 __attribute__((vector_size(64), aligned(8)));

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
__attribute__((target_clones("avx512f", "avx2", "default")))
#endif
static void gemm_minus(int m, int n, int k, const double *A, size_t lda, const double *B, size_t ldb, double *C, size_t ldc)
{
    double pack[8 * LU_NB], bp[6 * LU_NB], c[6][8];
    for (int j0 = 0; j0 < n; j0 += 6) {
        int nb = n - j0 < 6 ? n - j0 : 6;
        for (int l = 0; l < k; l++)
            for (int j = 0; j < 6; j++) bp[6 * l + j] = j < nb ? -B[l + (j0 + j) * ldb] : 0.0;
        for (int i0 = 0; i0 < m; i0 += 8) {
            int mb = m - i0 < 8 ? m - i0 : 8;
            const double *a = A + i0;
            size_t la = lda;
            if (mb < 8) {
                for (int l = 0; l < k; l++)
                    for (int i = 0; i < 8; i++) pack[8 * l + i] = i < mb ? A[i0 + i + l * lda] : 0.0;
                a = pack;
                la = 8;
            }
            for (int j = 0; j < 6; j++)
                for (int i = 0; i < 8; i++) c[j][i] = j < nb && i < mb ? C[i0 + i + (j0 + j) * ldc] : 0.0;
            gv8 c0 = *(gv8 *)c[0], c1 = *(gv8 *)c[1], c2 = *(gv8 *)c[2], c3 = *(gv8 *)c[3], c4 = *(gv8 *)c[4], c5 = *(gv8 *)c[5];
            for (int l = 0; l < k; l++) {
                const gv8 v = *(const gv8 *)(a + l * la);
                const double *t = bp + 6 * l;
                c0 += t[0] * v; c1 += t[1] * v; c2 += t[2] * v;
                c3 += t[3] * v; c4 += t[4] * v; c5 += t[5] * v;
            }
            *(gv8 *)c[0] = c0; *(gv8 *)c[1] = c1; *(gv8 *)c[2] = c2; *(gv8 *)c[3] = c3; *(gv8 *)c[4] = c4; *(gv8 *)c[5] = c5;
            for (int j = 0; j < nb; j++)
                for (int i = 0; i < mb; i++) C[i0 + i + (j0 + j) * ldc] = c[j][i];
        }
    }
}

/* The reference dgetrf (blocks of 64 columns, dgetrf2 for the panels) with the operations on every element in the same order. */
static void getrf_blocked(int n, double *A, int *ip, int *info)
{
    size_t ld = (size_t)n;
    *info = 0;
    for (int j = 0; j < n; j += LU_NB) {
        int jb = n - j < LU_NB ? n - j : LU_NB, m = n - j, st = 0;
        r_getrf2(&m, &jb, A + j + j * ld, &n, ip + j, &st);
        if (*info == 0 && st > 0) *info = st + j;
        for (int i = j; i < j + jb; i++) {
            ip[i] += j;
            int p = ip[i] - 1;
            if (p != i)
                for (int c = 0; c < n; c++) {
                    if (c == j) c = j + jb;                                       /* dgetrf2 has swapped its own columns */
                    if (c >= n) break;
                    double t = A[i + c * ld];
                    A[i + c * ld] = A[p + c * ld];
                    A[p + c * ld] = t;
                }
        }
        int r = j + jb;
        if (r >= n) break;
        for (int c = r; c < n; c++) {                                             /* dtrsm, left, lower, unit */
            double *b = A + j + c * ld;
            for (int k = 0; k < jb; k++)
                if (b[k] != 0.0) {
                    const double *a = A + j + (j + k) * ld;
                    for (int i = k + 1; i < jb; i++) b[i] -= b[k] * a[i];
                }
        }
        gemm_minus(n - r, n - r, jb, A + r + j * ld, ld, A + j + r * ld, ld, A + r + r * ld, ld);
    }
}

int pydyn_oct_solve(int n, int nrhs, const char *A, int64_t a0, int64_t a1, int trans, int typ, double *X, double *rc)
{
    double st[8 * 24 * 2 + 4 * 24], *F = n <= 13 ? st : (double *)malloc(sizeof(double) * (size_t)n * (2 * (size_t)n + 4));
    int ist[48], *iw = n <= 24 ? ist : (int *)malloc(sizeof(int) * 2 * (size_t)n);
    double *W = F + (size_t)n * n, *work = W + (size_t)n * n, r = 0.0;
    int info = 0, i2 = 0, ret = 0;
    const char *tr = trans ? "T" : "N";
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) F[i + (size_t)j * n] = *(const double *)(A + i * a0 + j * a1);
    if (typ < 0) typ = oct_type(n, F);
    if (typ == S_UPPER || typ == S_LOWER) {
        const char *ul = typ == S_UPPER ? "U" : "L";
        if (X) r_trtrs(ul, tr, "N", &n, &nrhs, F, &n, X, &n, &info, 1, 1, 1);
        r_trcon("1", ul, "N", &n, F, &n, &r, work, iw, &i2, 1, 1, 1);
        rc[0] = r;
        if (!X || r + 1.0 == 1.0 || isnan(r)) ret = 1;
        goto done;
    }
    double anorm = oct_norm1(n, F);
    if (typ == S_HERM) {
        memcpy(W, F, sizeof(double) * (size_t)n * n);
        r_potrf("L", &n, W, &n, &info, 1);
        if (info == 0) {
            r_pocon("L", &n, W, &n, &anorm, &r, work, iw, &i2, 1);
            if (!X) { rc[0] = r; ret = 1; goto done; }
            if (r + 1.0 == 1.0 || isnan(r)) rc[ret++] = r;
            else { r_potrs("L", &n, &nrhs, W, &n, X, &n, &i2, 1); goto done; }
        }
    }
    if (n > 2 * LU_NB && r_getrf2) getrf_blocked(n, F, iw + n, &info);
    else r_getrf(&n, &n, F, &n, iw + n, &info);
    if (info != 0) { ret = -1; goto done; }
    r_gecon("1", &n, F, &n, &anorm, &r, work, iw, &i2, 1);
    if (!X) { rc[0] = r; ret = 1; goto done; }
    if (r + 1.0 == 1.0 || isnan(r)) rc[ret++] = r;
    r_getrs(tr, &n, &nrhs, F, &n, iw + n, X, &n, &i2, 1);
done:
    if (F != st) free(F);
    if (iw != ist) free(iw);
    return ret;
}

/* the factorisation alone (tests): 0 the reference dgetrf, 1 the one above; returns info */
int pydyn_oct_getrf(int n, double *A, int *ip, int blocked)
{
    int info = 0;
    if (blocked) getrf_blocked(n, A, ip, &info);
    else r_getrf(&n, &n, A, &n, ip, &info);
    return info;
}
