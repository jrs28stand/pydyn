/* This file is part of pydyn.
 *
 * The multivariate Kalman filter with analytic derivatives in numpy's arithmetic (the default mode): the score
 * (analytic_derivation.multivariate_filter) and the score with the full Hessian (analytic_hessian.multivariate_filter_full), ports of
 * matlab/kalman/likelihood/{kalman_filter.m, kalman_filter_ss.m, computeDLIK.m} and computeDKalman/computeD2Kalman of Dynare 7.2
 * (Copyright (C) 2009-2026 Dynare Team, https://www.dynare.org), modified in 2026.  Octave mode: pydyn_ad_full in kalman.c.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
 * GNU General Public License (file LICENSE) for details.
 *
 * BIT FOR BIT WITH THE PYTHON CODE: which BLAS routine numpy calls, and whether it calls one, depends on the strides of the operands, so
 * every product below gets the strides the array has in Python (pages A[:, :, i] of arrays whose last axis is the parameter, columns
 * P[:, z] which numpy stores by columns, transposes).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t bint;
typedef struct { const double *p; bint s0, s1; } mat;                  /* a matrix as numpy sees it: strides in elements */

void pydyn_c_matmul(bint m, bint n, bint p, const double *A, bint am, bint an, const double *B, bint bn, bint bp, double *C);
int pydyn_forecast_error_inverse(bint k, const double *F, double tol, double *det, double *iF);

static mat M(const double *p, bint s0, bint s1) { mat a = {p, s0, s1}; return a; }
static mat Tr(mat a) { mat b = {a.p, a.s1, a.s0}; return b; }

/* C (m x p, C order) = A @ B */
static void mul(bint m, bint n, bint p, mat A, mat B, double *C) { pydyn_c_matmul(m, n, p, A.p, A.s0, A.s1, B.p, B.s0, B.s1, C); }

/* analytic_derivation_octave._mt: a 1 x 1 operand is a factor */
static void mt(bint m, bint n, bint p, mat A, mat B, double *C)
{
    if (n == 1 && (m == 1 || p == 1)) {
        for (bint i = 0; i < m; i++) for (bint j = 0; j < p; j++) C[i * p + j] = A.p[i * A.s0] * B.p[j * B.s1];
        return;
    }
    mul(m, n, p, A, B, C);
}

/* (A @ X) @ B for n x n matrices */
static void mt3(bint n, mat A, mat X, mat B, double *w, double *out) { mt(n, n, n, A, X, w); mt(n, n, n, M(w, n, 1), B, out); }

static void take_cols(bint mm, bint pp, const double *P, bint s0, bint s1, const int64_t *z, double *out)      /* P[:, z]: by columns */
{
    for (bint j = 0; j < pp; j++) for (bint i = 0; i < mm; i++) out[j * mm + i] = P[i * s0 + z[j] * s1];
}

static void take_rows(bint mm, bint pp, const double *P, bint s0, bint s1, const int64_t *z, double *out)      /* P[z, :] */
{
    for (bint j = 0; j < pp; j++) for (bint i = 0; i < mm; i++) out[j * mm + i] = P[z[j] * s0 + i * s1];
}

static double trace_(bint n, const double *A) { double s = 0.0; for (bint i = 0; i < n; i++) s = s + A[i * n + i]; return s; }

/* analytic_hessian._q: (u' M) v; su, sv: strides of the vectors */
static double quad_(bint n, const double *u, bint su, const double *A, const double *v, bint sv, double *w)
{
    double r;
    mt(1, n, n, M(u, 1, su), M(A, n, 1), w);
    mt(1, n, 1, M(w, n, 1), M(v, sv, 1), &r);
    return r;
}

static int moved(bint n, const double *K, double *oldK, int first, double tol)       /* np.max(np.abs(K - oldK)) > tol */
{
    double mx = -INFINITY; int anynan = 0;
    for (bint i = 0; i < n; i++) {
        double d = first ? fabs(K[i] - INFINITY) : fabs(K[i] - oldK[i]);
        if (isnan(d)) anynan = 1; else if (d > mx) mx = d;
        oldK[i] = K[i];
    }
    return !anynan && mx > tol;
}

/* v, F, iF, K = P[:, z] iF, W = P - K P[z, :], Pn = T W Tt + QQ.  Pzc (mm x pp by columns), Pzr (pp x mm). */
static int gain(bint mm, bint pp, const double *P, const double *T, mat Tt, const double *QQ, const double *H, const int64_t *z, double tol,
                double *F, double *iF, double *Pzc, double *Pzr, double *K, double *W, double *Pn, double *w, int score)
{
    double det;
    for (bint i = 0; i < pp; i++) for (bint j = 0; j < pp; j++) F[i * pp + j] = P[z[i] * mm + z[j]] + H[i * pp + j];
    if (pydyn_forecast_error_inverse(pp, F, tol, &det, iF) != 1) return 0;
    void (*f)(bint, bint, bint, mat, mat, double *) = score ? mul : mt;
    take_cols(mm, pp, P, mm, 1, z, Pzc); take_rows(mm, pp, P, mm, 1, z, Pzr);
    f(mm, pp, pp, M(Pzc, 1, mm), M(iF, pp, 1), K);
    f(mm, pp, mm, M(K, pp, 1), M(Pzr, mm, 1), W);
    for (bint i = 0; i < mm * mm; i++) W[i] = P[i] - W[i];
    f(mm, mm, mm, M(T, mm, 1), M(W, mm, 1), w);
    f(mm, mm, mm, M(w, mm, 1), Tt, Pn);
    for (bint i = 0; i < mm * mm; i++) Pn[i] = Pn[i] + QQ[i];
    return 1;
}

/* analytic_derivation.multivariate_filter.  Y: pp x smpl; DT, DOm, DP0: k x mm x mm; DYss: k x mm; DH: k x pp x pp (all C order).  ss_all: do
 * the periods of the steady-state phase inside the presample count?  -1: not known (status 4 when it matters).
 * Returns 0; 3: the Python code has to run; 4. */
int pydyn_ad_score_np(int by_rows, int k_, int mm_, int pp_, int smpl, int presample, int ss_all, double kalman_tol, double riccati_tol, const double *Y,
                      const double *a0, const double *P0, const double *T, const double *QQ, const double *H, const int64_t *z,
                      const double *DT, const double *DYss, const double *DOm, const double *DH, const double *DP0, double *DLIK,
                      double *dlik)
{
    const bint k = k_, mm = mm_, pp = pp_, nn = mm * mm, qq = pp * pp, np = mm * pp, kn = k * mm;
    double *buf = (double *)malloc(sizeof(double) * (size_t)(3 * mm + 9 * nn + k * nn + 9 * np + 6 * qq + k * (2 * qq + np) + 8 * kn + 3 * pp
                                                            + 2 * k * pp + 2 * k * np + 2 * k + 16)), *q = buf;
    if (!buf) return 3;
#define TAKE(name, count) double *name = q; q += (count)
    TAKE(a, mm); TAKE(tmp, mm); TAKE(ta, mm); TAKE(P, nn); TAKE(W, nn); TAKE(Pn, nn); TAKE(w, nn); TAKE(x1, nn); TAKE(x2, nn); TAKE(x3, nn);
    TAKE(Dt, nn); TAKE(x4, nn);
    TAKE(DP, k * nn); TAKE(Pzc, np); TAKE(Pzr, np); TAKE(K, np); TAKE(oldK, np); TAKE(y1, np); TAKE(y2, np);
    TAKE(F, qq); TAKE(iF, qq); TAKE(q1, qq); TAKE(DiF, qq); TAKE(DF, k * qq); TAKE(DK, k * np);
    TAKE(Da, kn); TAKE(dtmp, kn); TAKE(DKv, kn); TAKE(DvK, kn); TAKE(DTt, kn); TAKE(dT, kn);
    TAKE(v, pp); TAKE(iFv, pp); TAKE(Dv, k * pp); TAKE(Dzc, k * np); TAKE(Dzr, k * np); TAKE(DvF, k);
#undef TAKE
    int notsteady = 1, first = 1, status = 0;
    const mat T_ = M(T, mm, 1), Tt = M(T, 1, mm);
    memcpy(a, a0, sizeof(double) * mm); memcpy(P, P0, sizeof(double) * nn); memcpy(DP, DP0, sizeof(double) * k * nn);
    for (bint i = 0; i < kn; i++) Da[i] = 0.0;
    for (bint i = 0; i < k; i++) DLIK[i] = 0.0;
    for (int t = 0; t < smpl; t++) {
        for (bint i = 0; i < pp; i++) v[i] = Y[i * smpl + t] - a[z[i]];
        const int ss = !notsteady;
        if (ss && t < presample && ss_all < 0) { status = 4; goto done; }
        if (!ss && !gain(mm, pp, P, T, Tt, QQ, H, z, kalman_tol, F, iF, Pzc, Pzr, K, W, Pn, w, 1)) { status = 3; goto done; }
        mul(mm, pp, 1, M(K, pp, 1), M(v, 1, 1), ta);
        for (bint i = 0; i < mm; i++) tmp[i] = a[i] + ta[i];
        if (!ss) {
            /* DP[:, :, z] and DP[:, z, :]: the selected axis varies slowest in memory */
            for (bint j = 0; j < pp; j++) for (bint c = 0; c < k; c++) for (bint i = 0; i < mm; i++) {
                Dzc[(j * k + c) * mm + i] = DP[c * nn + i * mm + z[j]];
                Dzr[(j * k + c) * mm + i] = DP[c * nn + z[j] * mm + i];
            }
            for (bint c = 0; c < k; c++) {
                double *dP = DP + c * nn, *dF = DF + c * qq, *dK = DK + c * np;
                const mat dT_ = M(DT + c * nn, mm, 1);
                for (bint i = 0; i < pp; i++) for (bint j = 0; j < pp; j++) dF[i * pp + j] = dP[z[i] * mm + z[j]] + DH[c * qq + i * pp + j];
                mul(pp, pp, pp, M(iF, pp, 1), M(dF, pp, 1), q1);
                mul(pp, pp, pp, M(q1, pp, 1), M(iF, pp, 1), DiF);
                for (bint i = 0; i < qq; i++) DiF[i] = -DiF[i];
                mul(mm, pp, pp, M(Dzc + c * mm, 1, kn), M(iF, pp, 1), y1);
                mul(mm, pp, pp, M(Pzc, 1, mm), M(DiF, pp, 1), y2);
                for (bint i = 0; i < np; i++) dK[i] = y1[i] + y2[i];
                mul(mm, pp, mm, M(dK, pp, 1), M(Pzr, mm, 1), x1);
                mul(mm, pp, mm, M(K, pp, 1), M(Dzr + c * mm, kn, 1), x2);
                for (bint i = 0; i < nn; i++) Dt[i] = dP[i] - x1[i] - x2[i];
                mul(mm, mm, mm, dT_, M(W, mm, 1), w); mul(mm, mm, mm, M(w, mm, 1), Tt, x1);
                mul(mm, mm, mm, T_, M(Dt, mm, 1), w); mul(mm, mm, mm, M(w, mm, 1), Tt, x2);
                mul(mm, mm, mm, T_, M(W, mm, 1), w); mul(mm, mm, mm, M(w, mm, 1), Tr(dT_), x3);
                for (bint i = 0; i < nn; i++) x4[i] = x1[i] + x2[i] + x3[i] + DOm[c * nn + i];
                memcpy(dP, x4, sizeof(double) * nn);
            }
        }
        /* analytic_derivation._dlik_step; Dv (k x pp) is stored by columns */
        for (bint j = 0; j < pp; j++) for (bint c = 0; c < k; c++) Dv[j * k + c] = -Da[c * mm + z[j]] - DYss[c * mm + z[j]];
        for (bint c = 0; c < k; c++) mul(mm, pp, 1, M(DK + c * np, pp, 1), M(v, 1, 1), DKv + c * mm);
        mul(k, pp, mm, M(Dv, 1, k), M(K, 1, pp), DvK);
        for (bint i = 0; i < kn; i++) dtmp[i] = Da[i] + DKv[i] + DvK[i];
        mul(pp, pp, 1, M(iF, pp, 1), M(v, 1, 1), iFv);
        mul(k, pp, 1, M(Dv, 1, k), M(iFv, 1, 1), DvF);
        for (bint c = 0; c < k; c++) {
            /* np.einsum("ij,kji->k", iF, DF): a sum over j for each i, added up over i; np.einsum("i,kij,j->k", iFv, DF, iFv): the same (by_rows)
             * or one sum over all (i, j), as numpy's iterator groups the loop for this k and pp (_ckernel._einsum_by_rows) */
            const double *dF = DF + c * qq;
            double tr = 0.0, qd = 0.0;
            for (bint i = 0; i < pp; i++) {
                double s = 0.0, r = by_rows ? 0.0 : qd;
                for (bint j = 0; j < pp; j++) { s += iF[i * pp + j] * dF[j * pp + i]; r += iFv[i] * dF[i * pp + j] * iFv[j]; }
                tr = s + tr; qd = by_rows ? r + qd : r;
            }
            const double D = tr + 2 * DvF[c] - qd;
            if (t >= presample || (ss && ss_all)) DLIK[c] = DLIK[c] + D;
            dlik[(bint)t * k + c] = D / 2;
            mul(mm, mm, 1, M(DT + c * nn, mm, 1), M(tmp, 1, 1), DTt + c * mm);
        }
        mul(k, mm, mm, M(dtmp, mm, 1), Tt, dT);
        for (bint i = 0; i < kn; i++) Da[i] = DTt[i] + dT[i];
        mul(mm, mm, 1, T_, M(tmp, 1, 1), a);
        if (!ss) {
            memcpy(P, Pn, sizeof(double) * nn);
            notsteady = moved(np, K, oldK, first, riccati_tol);
            first = 0;
        }
    }
    for (bint i = 0; i < k; i++) DLIK[i] = DLIK[i] / 2;
done:
    free(buf);
    return status;
}

/* analytic_hessian.multivariate_filter_full.  The arrays of the derivatives as in Python (C order, the parameter on the last axis): DT, DOm,
 * DP0: mm x mm x k; DYss: mm x k; DH: pp x pp x k; D2T: mm^2 x nc, nc = k (k + 1) / 2, columns in Fortran order; D2Yss: mm x k x k; D2H:
 * pp x pp x k x k; D2Om, D2P0: nc full symmetric matrices mm x mm (dyn_unvech).  Hess: k x k.  Status as above. */
int pydyn_ad_full_np(int k_, int mm_, int pp_, int smpl, int presample, int ss_all, double kalman_tol, double riccati_tol, const double *Y,
                     const double *a0, const double *P0, const double *T, const double *QQ, const double *H, const int64_t *z,
                     const double *DT, const double *DYss, const double *DOm, const double *DH, const double *DP0, const double *D2T,
                     const double *D2Yss, const double *D2Om, const double *D2H, const double *D2P0, double *DLIK, double *Hess)
{
    const bint k = k_, mm = mm_, pp = pp_, nn = mm * mm, qq = pp * pp, np = mm * pp, kk = k * k, nc = k * (k + 1) / 2;
    size_t len = (size_t)(8 * mm + 16 * nn + 13 * np + 8 * qq + 6 * pp + 2 * k * nn + k * (np + 3 * qq + 2 * mm + pp + nn) + kk * (mm + np + qq)
                          + nc * (nn + qq + 1) + 3 * k + 2 * kk + 64);
    double *buf = (double *)malloc(sizeof(double) * len), *q = buf;
    if (!buf) return 3;
#define TAKE(name, count) double *name = q; q += (count)
    TAKE(a, mm); TAKE(tmp, mm); TAKE(m1, mm); TAKE(m2, mm); TAKE(m3, mm); TAKE(m4, mm); TAKE(d2t, mm);
    TAKE(P, nn); TAKE(W, nn); TAKE(Pn, nn); TAKE(Ttc, nn); TAKE(w, nn); TAKE(x1, nn); TAKE(x2, nn); TAKE(x3, nn); TAKE(x4, nn); TAKE(S, nn);
    TAKE(d2tmp, nn);
    TAKE(Pzc, np); TAKE(Pzr, np); TAKE(K, np); TAKE(oldK, np); TAKE(y1, np); TAKE(y2, np); TAKE(y3, np); TAKE(y4, np); TAKE(d2K, np);
    TAKE(zc, np); TAKE(zr, np);
    TAKE(F, qq); TAKE(iF, qq); TAKE(miF, qq); TAKE(q1, qq); TAKE(q2, qq); TAKE(q3, qq); TAKE(q4, qq); TAKE(d2F, qq);
    TAKE(v, pp); TAKE(p1, pp); TAKE(d2v, pp); TAKE(tDv, pp);
    TAKE(DP, k * nn); TAKE(DPn, k * nn); TAKE(DK, k * np); TAKE(DF, k * qq); TAKE(dFc, k * qq); TAKE(DiF, k * qq); TAKE(Da, k * mm);
    TAKE(dtmp, k * mm); TAKE(Dv, k * pp); TAKE(dt, k * nn);
    TAKE(D2a, kk * mm); TAKE(D2K, kk * np); TAKE(D2F, kk * qq); TAKE(D2P, nc * nn); TAKE(D2iF, nc * qq); TAKE(trc, nc);
    TAKE(DLt, k); TAKE(DL2, k); TAKE(t1, k); TAKE(Hs, kk); TAKE(H2, kk);
#undef TAKE
    const mat T_ = M(T, mm, 1), Tv = M(T, 1, mm);
#define PAGE(A_, n_, i_) M((A_) + (i_), (n_) * k, k)                    /* A[:, :, i] of an array (., n, k) */
#define PAGE2(A_, n_, j_, i_) M((A_) + (j_) * k + (i_), (n_) * kk, kk)  /* A[:, :, j, i] of an array (., n, k, k) */
    int notsteady = 1, first = 1, status = 0, ss = 0;
    memcpy(a, a0, sizeof(double) * mm); memcpy(P, P0, sizeof(double) * nn);
    memcpy(DP, DP0, sizeof(double) * k * nn); memcpy(D2P, D2P0, sizeof(double) * nc * nn);
    for (bint i = 0; i < mm; i++) for (bint j = 0; j < mm; j++) Ttc[i * mm + j] = T[j * mm + i];                  /* np.ascontiguousarray(T.T) */
    for (bint i = 0; i < k * mm; i++) { Da[i] = 0.0; dtmp[i] = 0.0; }
    for (bint i = 0; i < kk * mm; i++) D2a[i] = 0.0;
    for (bint i = 0; i < k; i++) { DLIK[i] = 0.0; DL2[i] = 0.0; }
    for (bint i = 0; i < kk; i++) { Hess[i] = 0.0; H2[i] = 0.0; Hs[i] = 0.0; }
    for (int t = 0; t < smpl; t++) {
        for (bint i = 0; i < pp; i++) v[i] = Y[i * smpl + t] - a[z[i]];
        ss = !notsteady;
        if (ss && t < presample && ss_all < 0) { status = 4; goto done; }
        if (!ss && !gain(mm, pp, P, T, M(Ttc, mm, 1), QQ, H, z, kalman_tol, F, iF, Pzc, Pzr, K, W, Pn, w, 0)) { status = 3; goto done; }
        const mat iF_ = M(iF, pp, 1), K_ = M(K, pp, 1), Pzc_ = M(Pzc, 1, mm), Pzr_ = M(Pzr, mm, 1), W_ = M(W, mm, 1), zc_ = M(zc, 1, mm),
                  zr_ = M(zr, mm, 1), v_ = M(v, 1, 1);
        mt(mm, pp, 1, K_, v_, m1);
        for (bint i = 0; i < mm; i++) tmp[i] = a[i] + m1[i];
        if (!ss) {
            for (bint i = 0; i < qq; i++) miF[i] = -iF[i];
            /* _dkalman */
            for (bint ii = 0; ii < k; ii++) {
                double *dFi = dFc + ii * qq, *diFi = DiF + ii * qq, *dti = dt + ii * nn;
                for (bint i = 0; i < pp; i++) for (bint j = 0; j < pp; j++) {
                    double x = DP[(z[i] * mm + z[j]) * k + ii] + DH[(i * pp + j) * k + ii];
                    dFi[i * pp + j] = x; DF[(i * pp + j) * k + ii] = x;
                }
                mt3(pp, M(miF, pp, 1), PAGE(DF, pp, ii), iF_, q1, diFi);
                take_cols(mm, pp, DP + ii, mm * k, k, z, zc);
                mt(mm, pp, pp, zc_, iF_, y1);
                mt(mm, pp, pp, Pzc_, M(diFi, pp, 1), y2);
                for (bint i = 0; i < np; i++) DK[i * k + ii] = y1[i] + y2[i];
                mt(mm, pp, mm, PAGE(DK, pp, ii), Pzr_, x1);
                take_rows(mm, pp, DP + ii, mm * k, k, z, zr);
                mt(mm, pp, mm, K_, zr_, x2);
                for (bint i = 0; i < nn; i++) dti[i] = DP[i * k + ii] - x1[i] - x2[i];                  /* Dtmp; dtmpi of _d2kalman */
                mt3(mm, PAGE(DT, mm, ii), W_, Tv, w, x1);
                mt3(mm, T_, M(dti, mm, 1), Tv, w, x2);
                mt3(mm, T_, W_, Tr(PAGE(DT, mm, ii)), w, x3);
                for (bint i = 0; i < nn; i++) DPn[i * k + ii] = x1[i] + x2[i] + x3[i] + DOm[i * k + ii];
            }
            /* _d2kalman (P, DP before the update) */
            bint c = 0;
            for (bint ii = 0; ii < k; ii++) for (bint jj = 0; jj <= ii; jj++, c++) {
                const mat dAi = PAGE(DT, mm, ii), dAj = PAGE(DT, mm, jj), dKi = PAGE(DK, pp, ii), dKj = PAGE(DK, pp, jj);
                const mat d2A = M(D2T + c, nc, mm * nc), dFj = M(dFc + jj * qq, pp, 1), dti = M(dt + ii * nn, mm, 1), dtj = M(dt + jj * nn, mm, 1);
                const mat diFi = M(DiF + ii * qq, pp, 1), diFj = M(DiF + jj * qq, pp, 1);
                double *d2P = D2P + c * nn, *d2iF = D2iF + c * qq;
                for (bint i = 0; i < pp; i++) for (bint j = 0; j < pp; j++)
                    d2F[i * pp + j] = d2P[z[i] * mm + z[j]] + D2H[(i * pp + j) * kk + jj * k + ii];
                for (bint i = 0; i < qq; i++) q4[i] = -diFi.p[i];
                mt3(pp, M(q4, pp, 1), dFj, iF_, q1, d2iF);
                mt3(pp, iF_, M(d2F, pp, 1), iF_, q1, q2);
                mt3(pp, iF_, dFj, diFi, q1, q3);
                for (bint i = 0; i < qq; i++) d2iF[i] = d2iF[i] - q2[i] - q3[i];
                take_cols(mm, pp, d2P, mm, 1, z, zc); mt(mm, pp, pp, zc_, iF_, y1);
                mt(mm, pp, pp, Pzc_, M(d2iF, pp, 1), y2);
                take_cols(mm, pp, DP + jj, mm * k, k, z, zc); mt(mm, pp, pp, zc_, diFi, y3);
                take_cols(mm, pp, DP + ii, mm * k, k, z, zc); mt(mm, pp, pp, zc_, diFj, y4);
                for (bint i = 0; i < np; i++) d2K[i] = y1[i] + y2[i] + y3[i] + y4[i];
                mt(mm, pp, mm, M(d2K, pp, 1), Pzr_, x1);
                take_rows(mm, pp, d2P, mm, 1, z, zr); mt(mm, pp, mm, K_, zr_, x2);
                take_rows(mm, pp, DP + jj, mm * k, k, z, zr); mt(mm, pp, mm, dKi, zr_, x3);
                take_rows(mm, pp, DP + ii, mm * k, k, z, zr); mt(mm, pp, mm, dKj, zr_, x4);
                for (bint i = 0; i < nn; i++) d2tmp[i] = d2P[i] - (x1[i] + x2[i] + x3[i] + x4[i]);
                const mat d2t_ = M(d2tmp, mm, 1);
                mt3(mm, d2A, W_, Tv, w, S);
#define ADD3(A_, X_, B_) mt3(mm, A_, X_, B_, w, x1); for (bint i = 0; i < nn; i++) S[i] = S[i] + x1[i]
                ADD3(T_, d2t_, Tv); ADD3(T_, W_, Tr(d2A));
                ADD3(dAi, dtj, Tv); ADD3(dAj, dti, Tv);
                ADD3(T_, dtj, Tr(dAi)); ADD3(T_, dti, Tr(dAj));
                ADD3(dAi, W_, Tr(dAj)); ADD3(dAj, W_, Tr(dAi));
#undef ADD3
                for (bint i = 0; i < np; i++) { D2K[(i * k + ii) * k + jj] = d2K[i]; D2K[(i * k + jj) * k + ii] = d2K[i]; }
                for (bint i = 0; i < qq; i++) { D2F[(i * k + ii) * k + jj] = d2F[i]; D2F[(i * k + jj) * k + ii] = d2F[i]; }
                for (bint r = 0; r < mm; r++) for (bint s = r; s < mm; s++) {                  /* the upper triangle, mirrored */
                    double x = S[r * mm + s] + D2Om[c * nn + r * mm + s];
                    d2P[r * mm + s] = x; d2P[s * mm + r] = x;
                }
                mt(pp, pp, pp, diFi, dFj, q1);                                               /* the trace of _hesst_ij */
                mt(pp, pp, pp, iF_, M(d2F, pp, 1), q2);
                for (bint i = 0; i < qq; i++) q1[i] = q1[i] + q2[i];
                trc[c] = trace_(pp, q1);
            }
            memcpy(DP, DPn, sizeof(double) * k * nn);
        }
        /* _dlik_full */
        for (bint i = 0; i < pp; i++) for (bint ii = 0; ii < k; ii++) Dv[i * k + ii] = -Da[z[i] * k + ii] - DYss[z[i] * k + ii];
        bint c = 0;
        for (bint ii = 0; ii < k; ii++) {
            const mat dKi = PAGE(DK, pp, ii), dTi = PAGE(DT, mm, ii), dvi = M(Dv + ii, k, 1);
            const double *diFi = DiF + ii * qq;
            mt(mm, pp, 1, dKi, v_, m1);
            mt(mm, pp, 1, K_, dvi, m2);
            for (bint i = 0; i < mm; i++) dtmp[i * k + ii] = Da[i * k + ii] + m1[i] + m2[i];
            for (bint jj = 0; jj <= ii; jj++, c++) {
                const mat dvj = M(Dv + jj, k, 1);
                const double *diFj = DiF + jj * qq, *d2iF = D2iF + c * qq;
                for (bint i = 0; i < pp; i++) d2v[i] = -D2Yss[(z[i] * k + jj) * k + ii] - D2a[(z[i] * k + jj) * k + ii];
                mt(mm, pp, 1, PAGE2(D2K, pp, jj, ii), v_, m1);
                mt(mm, pp, 1, PAGE(DK, pp, jj), dvi, m2);
                mt(mm, pp, 1, dKi, dvj, m3);
                mt(mm, pp, 1, K_, M(d2v, 1, 1), m4);
                for (bint i = 0; i < mm; i++) d2t[i] = D2a[(i * k + jj) * k + ii] + m1[i] + m2[i] + m3[i] + m4[i];
                mt(mm, mm, 1, M(D2T + c, nc, mm * nc), M(tmp, 1, 1), m1);
                mt(mm, mm, 1, PAGE(DT, mm, jj), M(dtmp + ii, k, 1), m2);
                mt(mm, mm, 1, dTi, M(dtmp + jj, k, 1), m3);
                mt(mm, mm, 1, T_, M(d2t, 1, 1), m4);
                for (bint i = 0; i < mm; i++) {
                    double x = m1[i] + m2[i] + m3[i] + m4[i];
                    D2a[(i * k + jj) * k + ii] = x; D2a[(i * k + ii) * k + jj] = x;
                }
                double ha = trc[c] + quad_(pp, v, 1, d2iF, v, 1, p1);
                double hb = quad_(pp, dvi.p, k, diFj, v, 1, p1);
                hb = hb + quad_(pp, dvi.p, k, iF, dvj.p, k, p1);
                hb = hb + quad_(pp, v, 1, diFi, dvj.p, k, p1);
                hb = hb + quad_(pp, v, 1, iF, d2v, 1, p1);
                Hs[ii * k + jj] = ha + 2 * hb;
            }
            mt(mm, mm, 1, dTi, M(tmp, 1, 1), m1);
            mt(mm, mm, 1, T_, M(dtmp + ii, k, 1), m2);
            for (bint i = 0; i < mm; i++) Da[i * k + ii] = m1[i] + m2[i];
            mt(pp, pp, pp, iF_, PAGE(DF, pp, ii), q1);
            t1[ii] = trace_(pp, q1);
            mt(pp, pp, pp, M(q1, pp, 1), iF_, q2);
            for (bint i = 0; i < pp; i++) tDv[i] = 2 * Dv[i * k + ii];
            double t2 = quad_(pp, tDv, 1, iF, v, 1, p1);
            DLt[ii] = t1[ii] + t2 - quad_(pp, v, 1, q2, v, 1, p1);
        }
        if (!ss) {
            if (t >= presample) {
                for (bint i = 0; i < k; i++) DLIK[i] = DLIK[i] + DLt[i];
                for (bint i = 0; i < kk; i++) Hess[i] = Hess[i] + Hs[i];
            }
            memcpy(P, Pn, sizeof(double) * nn);
            notsteady = moved(np, K, oldK, first, riccati_tol);
            first = 0;
        } else if (t >= presample || ss_all) {
            for (bint i = 0; i < k; i++) DL2[i] = DL2[i] + DLt[i];
            for (bint i = 0; i < kk; i++) H2[i] = H2[i] + Hs[i];
        }
        mt(mm, mm, 1, T_, M(tmp, 1, 1), a);
    }
    /* Hess + tril(Hess, -1)', minus half; then the steady-state phase */
    for (bint i = 0; i < k; i++) DLIK[i] = DLIK[i] / 2;
    for (int h = 0; h < 2; h++) {
        double *X = h ? H2 : Hess;
        for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) X[i * k + j] = X[i * k + j] + (j > i ? X[j * k + i] : 0.0);
    }
    for (bint i = 0; i < kk; i++) Hess[i] = -Hess[i] / 2;
    if (ss) {
        for (bint i = 0; i < k; i++) DLIK[i] = DLIK[i] + DL2[i] / 2;
        for (bint i = 0; i < kk; i++) Hess[i] = Hess[i] + (-H2[i] / 2);
    }
done:
    free(buf);
    return status;
}
