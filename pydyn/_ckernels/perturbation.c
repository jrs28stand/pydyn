/* This file is part of pydyn.
 *
 * The first-order solution (perturbation._solve_reduced, a port of matlab/stochastic_solver/dyn_first_order_solver.m of Dynare 7.2,
 * Copyright (C) 2009-2026 Dynare Team, https://www.dynare.org) and the Schur step of kalman.lyapunov_symm (matlab/lyapunov_symm.m,
 * Copyright (C) 2006-2026 Dynare Team) in C, modified in 2026.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
 * GNU General Public License (file LICENSE) for details.
 *
 * BIT FOR BIT WITH THE PYTHON CODE, which stays the definition: every step calls the library the Python code calls, with the same
 * arguments, workspace sizes included (they decide the block sizes).  LAPACK is scipy's (32-bit integers; pointers from
 * scipy.linalg.cython_lapack, set by pydyn_set_scipy_lapack), products and numpy.linalg.solve are numpy's (kalman.c).
 * Whatever is not a plain solution goes back to Python with a code.  With regroup (default mode) dgges's ordering step is regroup.c's: the same
 * steps, equal up to rounding.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t bint;
typedef int (*sel3_t)(double *, double *, double *);
typedef int (*sel2_t)(double *, double *);

/* kalman.c */
void pydyn_c_matmul(bint m, bint n, bint p, const double *A, bint am, bint an, const double *B, bint bn, bint bp, double *C);
int pydyn_np_solve(int n, int nrhs, const double *A, int64_t sa0, int64_t sa1, const double *B, int64_t sb0, int64_t sb1, double *X);

/* regroup.c */
int pydyn_rg_reorder(int n, double *S, double *T, double *Z, double c2, double *ar, double *ai, double *be, int *sdim);

static void (*l_geqrf)(int *, int *, double *, int *, double *, double *, int *, int *);
static void (*l_ormqr)(char *, char *, int *, int *, int *, double *, int *, double *, double *, int *, double *, int *, int *);
static void (*l_gges)(char *, char *, char *, sel3_t, int *, double *, int *, double *, int *, int *, double *, double *, double *,
                      double *, int *, double *, int *, double *, int *, int *, int *);
static void (*l_getrf)(int *, int *, double *, int *, int *, int *);
static void (*l_gecon)(char *, int *, double *, int *, double *, double *, double *, int *, int *);
static void (*l_getrs)(char *, int *, int *, double *, int *, int *, double *, int *, int *);
static void (*l_trtrs)(char *, char *, char *, int *, int *, double *, int *, double *, int *, int *);
static void (*l_gees)(char *, char *, sel2_t, int *, double *, int *, int *, double *, double *, double *, int *, double *, int *,
                      int *, int *);

void pydyn_set_scipy_lapack(void *geqrf, void *ormqr, void *gges, void *getrf, void *gecon, void *getrs, void *trtrs, void *gees)
{
    *(void **)&l_geqrf = geqrf; *(void **)&l_ormqr = ormqr; *(void **)&l_gges = gges; *(void **)&l_getrf = getrf;
    *(void **)&l_gecon = gecon; *(void **)&l_getrs = getrs; *(void **)&l_trtrs = trtrs; *(void **)&l_gees = gees;
}

/* scipy's dtrtrs for particle.c */
void pydyn_scipy_trtrs(char *uplo, char *trans, int n, int nrhs, double *A, double *B, int *info)
{
    l_trtrs(uplo, trans, "N", &n, &nrhs, A, &n, B, &n, info);
}

#if defined(__GNUC__)
static __thread double sel_c;
#else
static double sel_c;
#endif

/* perturbation._ordered_qz: lambda re, im, b: re * re + im * im < c2 * b * b */
static int sel_gges(double *re, double *im, double *b) { return *re * *re + *im * *im < sel_c * *b * *b; }

/* kalman._schur_sorted: lambda re, im: np.hypot(re, im) > threshold */
static int sel_gees(double *re, double *im) { return hypot(*re, *im) > sel_c; }

/* numpy's (ar + 1j * ai) / beta for a float array beta (Smith's division with a zero imaginary part of the divisor) */
static void np_cdiv(double ar, double ai, double b, double *out)
{
    double re = ar + (0.0 * ai - 1.0 * 0.0), im = 0.0 + (0.0 * 0.0 + 1.0 * ai);
    if (b == 0.0) { out[0] = re / fabs(b); out[1] = im / fabs(0.0); return; }
    double rat = 0.0 / b, scl = 1.0 / (b + 0.0 * rat);
    out[0] = (re + im * rat) * scl;
    out[1] = (im - re * rat) * scl;
}

/* perturbation._solve_reduced (QZ branch): fp E y(+1) + f0 y + fm y(-1) + fu u = 0, y = G y(-1) + H u.
 *   fm, f0, fp: n x n, fu: n x k, each with its strides in elements; lag, lead: flags per variable, or NULL: a variable is lagged (led)
 *   when its column of fm (fp) is not zero.
 * Out: G (n x n) and H (n x k) in C order; gx (nsfwrd x nspred, column-major, room for n x n); eig (room for 4 n; complex pairs when
 * cnt[5]); cnt = nstatic, npred, nboth, nfwrd, sdim, complex eigenvalues; rcond of the rank condition.
 * Returns 0; 1: the Python code has to run (non-finite Jacobian, a LAPACK failure, a singular system); 2: an eigenvalue 0/0; 3: the
 * Blanchard-Kahn conditions fail; 5: the rank condition fails (eig and cnt are set for 2, 3, 5). */
int pydyn_first_order(int n_, int k_, const double *fm, int64_t m0, int64_t m1, const double *f0, int64_t c0, int64_t c1,
                      const double *fp, int64_t p0, int64_t p1, const double *fu, int64_t u0, int64_t u1, const unsigned char *lag,
                      const unsigned char *lead, double qz, double zt, double *G, double *H, double *gx, double *eig, int *cnt,
                      double *rcond, int regroup)
{
    bint n = n_, k = k_;
    int status = 1;
    int *ov = (int *)malloc(sizeof(int) * (size_t)(8 * n + 8));
    if (!ov) return 1;
    int *cls = ov + n, *piv = cls + n, *iw = piv + 2 * n;                   /* iw: 2 n (dgecon), then bwork of dgges */
    bint cn[4] = {0, 0, 0, 0}, pos = 0;
    for (bint j = 0; j < n; j++) {
        int lg = 0, ld = 0;
        if (lag) lg = lag[j] != 0;
        else for (bint i = 0; i < n && !lg; i++) lg = fm[i * m0 + j * m1] != 0;
        if (lead) ld = lead[j] != 0;
        else for (bint i = 0; i < n && !ld; i++) ld = fp[i * p0 + j * p1] != 0;
        cls[j] = lg ? (ld ? 2 : 1) : (ld ? 3 : 0);
        cn[cls[j]]++;
    }
    for (int c = 0; c < 4; c++) for (bint j = 0; j < n; j++) if (cls[j] == c) ov[pos++] = (int)j;
    const bint ns = cn[0], np = cn[1], nb = cn[2], nf = cn[3];
    const bint sp = np + nb, sf = nb + nf, nd = sp + sf, dy = n - ns;       /* nspred, nsfwrd, size of the pencil, ndyn */
    const bint nc = sp + n + sf + k;
    for (int c = 0; c < 4; c++) cnt[c] = (int)cn[c];
    cnt[4] = 0; cnt[5] = 0;
    *rcond = 0.0;
    const bint lwq = 3 * ns > 1 ? 3 * ns : 1, lwo = 64 * nc > 1 ? 64 * nc : 1, lwg = 8 * nd + 16;
    bint lw = lwo > lwg ? lwo : lwg;
    if (4 * n > lw) lw = 4 * n;
    size_t tot = (size_t)(n * nc + n * ns + ns + lw + 3 * nd * nd + 3 * nd + 3 * sf * sf + 4 * sp * sp + 2 * n * sp + 3 * ns * sp + ns * ns
                          + n * n + n * k + 64);
    double *buf = (double *)malloc(sizeof(double) * tot);
    if (!buf) { free(ov); return 1; }
    double *aa = buf, *qr = aa + n * nc, *tau = qr + n * ns, *work = tau + ns, *S = work + lw, *T = S + nd * nd, *w = T + nd * nd;
    double *ar = w + nd * nd, *ai = ar + nd, *be = ai + nd, *lu = be + nd, *X1 = lu + sf * sf, *X2 = X1 + sp * sp, *hx = X2 + sp * sp;
    double *T11 = hx + sp * sp, *ghx = T11 + sp * sp, *Cgx = ghx + n * sp, *t1 = Cgx + n * sp, *t2 = t1 + ns * sp, *rhs = t2 + ns * sp;
    double *B11 = rhs + ns * sp, *A_ = B11 + ns * ns, *X = A_ + n * n;
    int info = 0, N = (int)n, in;

    /* [A | B | C | fu]: lagged states, all current variables, led jumpers, shocks (decision-rule order), column-major */
    double *d = aa;
#define COLUMN(x_, s0_, off_) do { const double *x = (x_) + (off_); for (bint i = 0; i < n; i++) { double v = x[i * (s0_)]; \
        if (!isfinite(v)) goto done; *d++ = v; } } while (0)
    for (bint j = 0; j < sp; j++) COLUMN(fm, m0, ov[ns + j] * m1);
    for (bint j = 0; j < n; j++) COLUMN(f0, c0, ov[j] * c1);
    for (bint j = 0; j < sf; j++) COLUMN(fp, p0, ov[ns + np + j] * p1);
    for (bint j = 0; j < k; j++) COLUMN(fu, u0, j * u1);
#undef COLUMN
    if (ns) {
        int ns_ = (int)ns, l1 = (int)lwq, l2 = (int)lwo, nc_ = (int)nc;
        memcpy(qr, aa + sp * n, sizeof(double) * (size_t)(n * ns));
        l_geqrf(&N, &ns_, qr, &N, tau, work, &l1, &info);
        l_ormqr("L", "T", &N, &nc_, &ns_, qr, &N, tau, aa, &N, work, &l2, &info);
        if (info) goto done;
    }
    const double *A = aa, *B = aa + sp * n, *C = B + n * n, *FU = C + sf * n;
    if (nd) {
        in = (int)nd;
        /* E (first matrix of the pencil, overwritten by S) and D (T) */
        memset(S, 0, sizeof(double) * (size_t)(2 * nd * nd));
        for (bint j = 0; j < np; j++) for (bint i = 0; i < dy; i++) T[j * nd + i] = B[(ns + j) * n + ns + i];
        for (bint j = 0; j < sf; j++) for (bint i = 0; i < dy; i++) T[(sp + j) * nd + i] = C[j * n + ns + i];
        for (bint j = 0; j < sp; j++) for (bint i = 0; i < dy; i++) S[j * nd + i] = -A[j * n + ns + i];
        for (bint j = 0; j < sf; j++) for (bint i = 0; i < dy; i++) S[(sp + j) * nd + i] = -B[(ns + np + j) * n + ns + i];
        for (bint r = 0; r < nb; r++) { T[(np + r) * nd + dy + r] = 1.0; S[(sp + r) * nd + dy + r] = 1.0; }
        double vsl;
        int one = 1, l3 = (int)lwg, sdim = 0;
        sel_c = qz * qz;
        int ordered = 0;
        double *kept = regroup && nd > 7 ? (double *)malloc(sizeof(double) * (size_t)(2 * nd * nd)) : NULL;
        if (kept) {                                     /* dgges without ordering, then its ordering step in regroup.c: up to rounding the same */
            memcpy(kept, S, sizeof(double) * (size_t)(2 * nd * nd));
            l_gges("N", "V", "N", sel_gges, &in, S, &in, T, &in, &sdim, ar, ai, be, &vsl, &one, w, &in, work, &l3, iw, &info);
            ordered = info == 0 && pydyn_rg_reorder(in, S, T, w, sel_c, ar, ai, be, &sdim);
            if (!ordered) memcpy(S, kept, sizeof(double) * (size_t)(2 * nd * nd));
            free(kept);
        }
        if (!ordered) l_gges("N", "V", "S", sel_gges, &in, S, &in, T, &in, &sdim, ar, ai, be, &vsl, &one, w, &in, work, &l3, iw, &info);
        if (info) goto done;
        cnt[4] = sdim;
        for (bint i = 0; i < nd; i++) if (ai[i] != 0) cnt[5] = 1;                   /* (NaN != 0) */
        for (bint i = 0; i < nd; i++) {
            if (cnt[5]) np_cdiv(ar[i], ai[i], be[i], eig + 2 * i);
            else eig[i] = ar[i] / be[i];
        }
        for (bint i = 0; i < nd; i++) {
            double al = cnt[5] ? hypot(ar[i], ai[i]) : fabs(ar[i]);
            if (al <= zt && fabs(be[i]) <= zt) { status = 2; goto done; }
        }
        if (sdim != sp) { status = 3; goto done; }
    }
#define W(i_, j_) w[(j_) * nd + (i_)]
    if (sf) {
        int sf_ = (int)sf, sp_ = (int)sp;
        double an = 0.0, rc = 0.0;
        for (bint i = 0; i < sf; i++) {                                     /* np.abs(w22).sum(axis=1).max() */
            double s = 0.0;
            for (bint j = 0; j < sf; j++) { double v = W(sp + i, sp + j); lu[i * sf + j] = v; s += fabs(v); }
            if (i == 0 || s > an || isnan(s)) an = s;
        }
        l_getrf(&sf_, &sf_, lu, &sf_, piv, &info);                          /* w22.T */
        if (info == 0) l_gecon("1", &sf_, lu, &sf_, &an, &rc, work, iw, &info);
        else if (info < 0) goto done;
        *rcond = rc;
        if (rc < 1e-9) { status = 5; goto done; }
        for (bint j = 0; j < sp; j++) for (bint i = 0; i < sf; i++) gx[j * sf + i] = W(j, sp + i);              /* w12.T */
        if (sp) l_getrs("N", &sf_, &sp_, lu, &sf_, piv, gx, &sf_, &info);
        for (bint i = 0; i < sf * sp; i++) gx[i] = -gx[i];                  /* jumpers on states */
    }
    if (sp) {
        /* hx = w11 T11^-1 S11 w11^-1: transition matrix of the states */
        int sp_ = (int)sp;
        for (bint j = 0; j < sp; j++) for (bint i = 0; i < sp; i++) { T11[j * sp + i] = T[j * nd + i]; X1[j * sp + i] = W(j, i); }
        l_trtrs("U", "T", "N", &sp_, &sp_, T11, &sp_, X1, &sp_, &info);
        if (pydyn_np_solve(sp_, sp_, w, nd, 1, S, nd, 1, X2)) goto done;    /* solve(w11.T, S11.T) */
        pydyn_c_matmul(sp, sp, sp, X1, sp, 1, X2, 1, sp, hx);
    }
    for (bint i = 0; i < sp * sp; i++) ghx[ns * sp + i] = hx[i];
    for (bint i = 0; i < nf; i++) for (bint j = 0; j < sp; j++) ghx[(ns + sp + i) * sp + j] = gx[j * sf + nb + i];
    pydyn_c_matmul(n, sf, sp, C, 1, n, gx, 1, sf, Cgx);
    if (ns && sp) {
        int ns_ = (int)ns, sp_ = (int)sp;
        pydyn_c_matmul(ns, sp, sp, Cgx, sp, 1, hx, sp, 1, t1);
        pydyn_c_matmul(ns, dy, sp, B + ns * n, 1, n, ghx + ns * sp, sp, 1, t2);
        for (bint i = 0; i < ns; i++) for (bint j = 0; j < sp; j++) rhs[j * ns + i] = -t1[i * sp + j] - A[j * n + i] - t2[i * sp + j];
        for (bint j = 0; j < ns; j++) memcpy(B11 + j * ns, B + j * n, sizeof(double) * (size_t)ns);
        l_trtrs("U", "N", "N", &ns_, &sp_, B11, &ns_, rhs, &ns_, &info);
        for (bint i = 0; i < ns; i++) for (bint j = 0; j < sp; j++) ghx[i * sp + j] = rhs[j * ns + i];
    }
    memset(G, 0, sizeof(double) * (size_t)(n * n));
    for (bint i = 0; i < n; i++) for (bint j = 0; j < sp; j++) G[ov[i] * n + ov[ns + j]] = ghx[i * sp + j];
    if (k) {
        memcpy(A_, B, sizeof(double) * (size_t)(n * n));
        for (bint j = 0; j < sp; j++) for (bint i = 0; i < n; i++) A_[(ns + j) * n + i] += Cgx[i * sp + j];
        if (pydyn_np_solve(N, k_, A_, 1, n, FU, 1, n, X)) goto done;
        for (bint i = 0; i < n; i++) for (bint j = 0; j < k; j++) H[ov[i] * k + j] = -X[i * k + j];
    }
    status = 0;
done:
    free(buf); free(ov);
    return status;
}

/* pydyn_lyap_backsub_np (kalman.c): kalman._lyap_backsub */
int pydyn_lyap_backsub_np(int n, int nk, const double *ST, int64_t s0, int64_t s1, const double *Bm, int64_t bs0, int64_t bs1, double *X,
                          int exact_zero, double cthr);

/* kalman._schur_sorted of a finite matrix of order n >= 2 (strides in elements): dgees with the eigenvalues of modulus above threshold first,
 * U and T column-major, *k their number.  0, or 1 when the Python code has to run. */
int pydyn_schur_sorted(int n_, const double *a, int64_t s0, int64_t s1, double threshold, double *U, double *T, int *k)
{
    bint n = n_;
    int N = n_, sdim = 0, info = 0, lw = -1;
    double q = 0.0;
    for (bint j = 0; j < n; j++) for (bint i = 0; i < n; i++) {
        double v = a[i * s0 + j * s1];
        if (!isfinite(v)) return 1;
        T[j * n + i] = v;
    }
    int *bw = (int *)malloc(sizeof(int) * (size_t)n);
    double *wr = (double *)malloc(sizeof(double) * (size_t)(2 * n)), *work = NULL;
    int st = 1;
    if (!bw || !wr) goto done;
    sel_c = threshold;
    l_gees("V", "N", sel_gees, &N, T, &N, &sdim, wr, wr + n, U, &N, &q, &lw, bw, &info);     /* workspace size, as scipy asks for it */
    lw = (int)q;
    if (info || lw < 1) goto done;
    work = (double *)malloc(sizeof(double) * (size_t)lw);
    if (!work) goto done;
    l_gees("V", "S", sel_gees, &N, T, &N, &sdim, wr, wr + n, U, &N, work, &lw, bw, &info);
    *k = sdim;
    st = info != 0;
done:
    free(bw); free(wr); free(work);
    return st;
}

/* kalman.lyapunov_symm for n >= 2, given its Schur step (U, T column-major, k roots left out): x (n x n, C order) = U2 X U2' with X the
 * solution on the block k:.  b: strides in elements.  0, or 1 when the Python code has to run. */
int pydyn_lyapunov_np(int n_, int k_, const double *U, const double *T, const double *b, int64_t b0, int64_t b1, double cthr, double *x)
{
    bint n = n_, k = k_, m = n - k;
    if (m == 0) { memset(x, 0, sizeof(double) * (size_t)(n * n)); return 0; }
    double *w = (double *)malloc(sizeof(double) * (size_t)(2 * m * m + n * m));
    if (!w) return 1;
    double *B = w, *X = B + m * m, *t = X + m * m;
    const double *U2 = U + k * n;
    pydyn_c_matmul(m, n, n, U2, n, 1, b, b0, b1, t);                         /* U2.T @ b @ U2 */
    pydyn_c_matmul(m, n, m, t, n, 1, U2, 1, n, B);
    memset(X, 0, sizeof(double) * (size_t)(m * m));
    int st = pydyn_lyap_backsub_np((int)m, 0, T + k * n + k, 1, n, B, m, 1, X, 0, cthr);
    if (!st) {
        pydyn_c_matmul(n, m, m, U2, 1, n, X, m, 1, t);                       /* U2 @ x @ U2.T */
        pydyn_c_matmul(n, m, n, t, m, 1, U2, n, 1, x);
    }
    free(w);
    return st;
}

/* The loop of optimal_policy.discretionary_policy_engine in the default mode (discretionary_policy_engine.m of Dynare 7.2, Copyright (C)
 * 2007-2026 Dynare Team), with numpy's products (in the layouts numpy would see: a transposed view is given by its strides), solve, inverse,
 * 1-norm (column sums row after row) and NaN-propagating maxima.  All arrays are C-contiguous; n equations (auxiliary ones included), m
 * instruments.  H (n x n) and F (m x n) hold the initial rule on entry and the last one on return; A3DPD (m x n) and Dinv (n x n) are those
 * of the last iteration.  Returns 1 (converged), 2 (too many iterations), 3 (NaN); 0: the Python code has to run (a singular matrix, a
 * Sylvester solution that is not finite). */
static void dp_mm(bint m, bint n, bint p, const double *A, const double *B, double *C) { pydyn_c_matmul(m, n, p, A, n, 1, B, p, 1, C); }

static double dp_norm1(bint n, const double *A, double *col)
{
    for (bint j = 0; j < n; j++) col[j] = fabs(A[j]);
    for (bint i = 1; i < n; i++) for (bint j = 0; j < n; j++) col[j] += fabs(A[i * n + j]);
    double x = col[0];
    for (bint j = 1; j < n; j++) if (col[j] > x || col[j] != col[j]) x = col[j];
    return x;
}

int pydyn_discretion(int n_, int m_, const double *A00, const double *A11, const double *A22, const double *A33, const double *A44,
                     const double *WW, const double *Q, double beta, double tol, int maxit, double *H, double *F, double *A3DPD,
                     double *Dinv, int *iterations)
{
    const bint n = n_, m = m_, nn = n * n, nm = n * m, mm = m * m;
    double *w = (double *)malloc(sizeof(double) * (size_t)(12 * nn + 6 * nm + 2 * mm + n + 8));
    if (!w) return 0;
    double *P = w, *g = P + nn, *h = g + nn, *t = h + nn, *v = t + nn, *D = v + nn, *t2 = D + nn, *I = t2 + nn, *H1 = I + nn, *WQ = H1 + nn;
    double *g2 = WQ + nn, *h2 = g2 + nn, *bF = h2 + nn, *F1 = bF + nm, *u = F1 + nm, *u2 = u + nm, *X = u2 + nm, *Y = X + nm;
    double *Z = Y + nm, *S = Z + mm, *col = S + mm;
    int code = 0, it = 0;
    for (bint i = 0; i < nn; i++) I[i] = 0.0;
    for (bint i = 0; i < n; i++) I[i * n + i] = 1.0;
    for (;;) {
        it++;
        /* WQ = WW + beta * F.T @ Q @ F */
        for (bint i = 0; i < nm; i++) bF[i] = beta * F[i];                    /* beta * F.T: F's memory, read by columns */
        pydyn_c_matmul(n, m, m, bF, 1, n, Q, m, 1, u);
        dp_mm(n, m, n, u, F, t);
        for (bint i = 0; i < nn; i++) WQ[i] = WW[i] + t[i];
        /* v = d + g v h by doubling, g = beta * H.T (by columns), h = H */
        for (bint i = 0; i < nn; i++) { g[i] = beta * H[i]; P[i] = WQ[i]; h[i] = H[i]; }
        bint g0 = 1, g1 = n;
        double *gc = g, *gn = g2, *hc = h, *hn = h2;
        for (int k = 0; k < maxit; k++) {
            pydyn_c_matmul(n, n, n, gc, g0, g1, P, n, 1, t);
            dp_mm(n, n, n, t, hc, v);
            for (bint i = 0; i < nn; i++) P[i] += v[i];
            double a = dp_norm1(n, v, col), b = dp_norm1(n, P, col);
            if (a <= tol * b) break;
            pydyn_c_matmul(n, n, n, gc, g0, g1, gc, g0, g1, gn);
            { double *s = gc; gc = gn; gn = s; } g0 = n; g1 = 1;
            dp_mm(n, n, n, hc, hc, hn);
            { double *s = hc; hc = hn; hn = s; }
        }
        for (bint i = 0; i < nn; i++) if (!isfinite(P[i])) goto done;
        /* D = A00 - A22 @ H - A44 @ F */
        dp_mm(n, n, n, A22, H, t);
        dp_mm(n, m, n, A44, F, t2);
        for (bint i = 0; i < nn; i++) D[i] = (A00[i] - t[i]) - t2[i];
        if (pydyn_np_solve((int)n, (int)n, D, n, 1, I, n, 1, Dinv)) goto done;
        /* A3DPD = A33.T @ Dinv.T @ P @ Dinv */
        pydyn_c_matmul(m, n, n, A33, 1, m, Dinv, 1, n, u);
        dp_mm(m, n, n, u, P, u2);
        dp_mm(m, n, n, u2, Dinv, A3DPD);
        /* F1 = -solve(Q + A3DPD @ A33, A3DPD @ A11) */
        dp_mm(m, n, m, A3DPD, A33, Z);
        for (bint i = 0; i < mm; i++) S[i] = Q[i] + Z[i];
        dp_mm(m, n, n, A3DPD, A11, X);
        if (pydyn_np_solve((int)m, (int)n, S, m, 1, X, n, 1, F1)) goto done;
        for (bint i = 0; i < nm; i++) F1[i] = -F1[i];
        /* H1 = Dinv @ (A11 + A33 @ F1) */
        dp_mm(n, m, n, A33, F1, t);
        for (bint i = 0; i < nn; i++) t[i] = A11[i] + t[i];
        dp_mm(n, n, n, Dinv, t, H1);
        double NQ = 0.0;
        int nan = 0;
        for (bint i = 0; i < nn; i++) { double d = fabs(H1[i] - H[i]); if (d != d) nan = 1; else if (d > NQ) NQ = d; }
        for (bint i = 0; i < nm; i++) { double d = fabs(F1[i] - F[i]); if (d != d) nan = 1; else if (d > NQ) NQ = d; }
        int rc = nan ? 3 : it > maxit ? 2 : NQ < tol ? 1 : 0;
        memcpy(H, H1, sizeof(double) * (size_t)nn);
        memcpy(F, F1, sizeof(double) * (size_t)nm);
        if (rc) { code = rc; break; }
    }
done:
    *iterations = it;
    free(w);
    return code;
}
