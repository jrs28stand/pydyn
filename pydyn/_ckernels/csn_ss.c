/* This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
 *
 * The pruned skewed Kalman filter (csn.c: pydyn_skewed_filter) with the approximation of Mendell and Elston, another order of the same
 * calculation, for the default mode.
 *
 * The closed skew normal state is a normal state x together with q latent normal variables w, conditional on w >= nu (one group of w per
 * period, correlated with the shocks of that period only).  The matrices of the filter are moments of (x, w):  Gamma*Sigma = cov(w, x) and
 * Delta + Gamma*Sigma*Gamma' = var(w).  Two things follow.
 *  - Nothing has to be inverted but the variance of the prediction error: the pseudo-inverse of the variance of all the variables cancels.
 *  - Given the data up to period t, the covariance of w(j) (period sj) and w(k) (period sk > sj) is  -m(j, sk)*N*m(k)'  with vectors as long as the
 *    vector of states, so a pass of the approximation over the q variables, one after the other in the same order, needs a matrix of the size of the
 *    states per period (S below: what the variables passed so far have taught about the state) instead of the q x q matrix: periods * states^3
 *    operations instead of q^3 / 3.
 * The variables that csn_prune_distribution drops are those of the filter in csn.c: the largest correlation of w with every endogenous
 * variable.  Of the two distribution functions of a period the one that belongs to the prediction is that of the period before, times the
 * distribution function of the new w, unless variables have been dropped.
 * Column-major matrices. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
#define CLONES __attribute__((target_clones("avx512f", "avx2", "default"), optimize("O3")))
typedef long I;

int pydyn_ola_inv_det_rcond(int n, const double *F, int want_inv, int shared_type, double *rc_out, double *det_out, double *iF);
int pydyn_mendell_elston(int64_t n, double *Z, double *R, double cut1, double cut2, int fast, double *w, double *out);

/* C (m x n) = A (m x k) * B (k x n) */
CLONES static void mul(I m, I k, I n, const double *restrict A, const double *restrict B, double *restrict C)
{
    for (I j = 0; j < n; j++) {
        double *restrict c = C + j * m;
        const double *b = B + j * k;
        for (I i = 0; i < m; i++) c[i] = 0.0;
        I l = 0;
        for (; l + 4 <= k; l += 4) {
            const double *restrict a = A + l * m, b0 = b[l], b1 = b[l + 1], b2 = b[l + 2], b3 = b[l + 3];
            for (I i = 0; i < m; i++) c[i] += (b0 * a[i] + b1 * a[i + m]) + (b2 * a[i + 2 * m] + b3 * a[i + 3 * m]);
        }
        for (; l < k; l++) {
            const double t = b[l], *restrict a = A + l * m;
            for (I i = 0; i < m; i++) c[i] += t * a[i];
        }
    }
}

/* C (n x n) = A * B' for a symmetric result: the lower triangle, mirrored */
CLONES static void mult_sym(I n, I k, const double *restrict A, const double *restrict B, double *restrict C)
{
    for (I j = 0; j < n; j++) {
        double *restrict c = C + j * n;
        for (I i = j; i < n; i++) c[i] = 0.0;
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
    for (I j = 0; j < n; j++) for (I i = j + 1; i < n; i++) C[j + i * n] = C[i + j * n];
}

static double dot(I n, const double *a, const double *b)
{
    double s = 0.0;
    for (I i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

/* The Cholesky factor L (n x n, lower triangle, the diagonal inverted) of A; 1 if A is not positive definite. */
static int chol(I n, const double *A, double *L)
{
    for (I j = 0; j < n; j++) {
        double d = A[j + j * n];
        for (I k = 0; k < j; k++) d -= L[j + k * n] * L[j + k * n];
        if (!(d > 0.0)) return 1;
        d = 1.0 / sqrt(d);
        L[j + j * n] = d;
        for (I i = j + 1; i < n; i++) {
            double x = A[i + j * n];
            for (I k = 0; k < j; k++) x -= L[i + k * n] * L[j + k * n];
            L[i + j * n] = x * d;
        }
    }
    return 0;
}

/* X (n x m) = L^-1 * B, and X = L'^-1 * B (X may be B) */
static void forward(I n, I m, const double *L, const double *B, double *X)
{
    for (I j = 0; j < m; j++) for (I i = 0; i < n; i++) {
        double x = B[i + j * n];
        for (I k = 0; k < i; k++) x -= L[i + k * n] * X[k + j * n];
        X[i + j * n] = x * L[i + i * n];
    }
}

static void backward(I n, I m, const double *L, const double *B, double *X)
{
    for (I j = 0; j < m; j++) for (I i = n - 1; i >= 0; i--) {
        double x = B[i + j * n];
        for (I k = i + 1; k < n; k++) x -= L[k + i * n] * X[k + j * n];
        X[i + j * n] = x * L[i + i * n];
    }
}

/* What the variables w of one period need: L (ns x ns) the state's transition given its observations; Mp (ns x ne) cov(state after the period, w);
 * q (ns x ne): minus the covariance of w with an earlier w is u'q, u the covariance of the earlier one with the state before the period; E (ne x ne)
 * and zz (ne) the covariance matrix and the mean of w - nu, all given the data so far; live (ne). */
typedef struct { double *L, *Mp, *q, *E, *zz; char *live; int nlive; } group;

/* What the variables passed so far have taught about the state: S and b (zero while any is 0), the sum of the logarithms, and work space. */
typedef struct { double *S, *LS, *Sn, *b, *bn, *Sq, *u, *G, *z, sum; int any; } passed;
#define PASS_WORK(ns, ne) (4 * (ns) * (ns) + 3 * (ns) + 2 * (ns) * (ne) + (ne) * (ne) + (ne))

static void start_pass(passed *v, double *work, I ns, I ne)
{
    v->S = work; v->LS = v->S + ns * ns; v->Sn = v->LS + ns * ns; v->b = v->Sn + ns * ns; v->bn = v->b + ns; v->Sq = v->bn + ns; v->u = v->Sq + ns * ne;
    v->G = v->u + ns * ne; v->z = v->G + ne * ne; v->sum = 0.0; v->any = 0;
}

/* The approximation of Mendell and Elston over the live variables of one period.  Returns 1 where a conditional variance is negative. */
CLONES static int step(const group *p, I ns, I ne, passed *v)
{
    const double root2 = sqrt(2.0), root2pi = sqrt(2.0 * PI);
    double *S = v->S, *LS = v->LS, *Sn = v->Sn, *b = v->b, *bn = v->bn, *Sq = v->Sq, *u = v->u, *G = v->G, *z = v->z;
    int any = v->any;
    if (!any && !p->nlive) return 0;
    if (any) { mul(ns, ns, ns, p->L, S, LS); mul(ns, ns, 1, p->L, b, bn); mult_sym(ns, ns, LS, p->L, Sn); }
    else { memset(Sn, 0, sizeof(double) * (size_t)(ns * ns)); memset(bn, 0, sizeof(double) * (size_t)ns); }
    if (p->nlive) {
        for (I k = 0; k < ne; k++) {
            if (!p->live[k]) continue;
            const double *qk = p->q + k * ns, e = p->E[k + k * ne];
            if (!(e >= 0)) return 1;
            const double top = 6.0 * sqrt(e);
            double x = p->zz[k];
            if (x > top) x = top;
            if (x < -top) x = -top;
            memcpy(u + k * ns, p->Mp + k * ns, sizeof(double) * (size_t)ns);
            if (any) {
                double *restrict sq = Sq + k * ns, *restrict uk = u + k * ns;
                for (I i = 0; i < ns; i++) sq[i] = 0.0;
                for (I l = 0; l < ns; l++) { const double t = qk[l], *restrict c = S + l * ns; for (I i = 0; i < ns; i++) sq[i] += t * c[i]; }
                for (I l = 0; l < ns; l++) { const double t = qk[l], *restrict c = LS + l * ns; for (I i = 0; i < ns; i++) uk[i] += t * c[i]; }
                x -= dot(ns, b, qk);
                for (I j = 0; j <= k; j++) if (p->live[j]) G[k + j * ne] = p->E[k + j * ne] - dot(ns, Sq + j * ns, qk);
            } else for (I j = 0; j <= k; j++) G[k + j * ne] = p->E[k + j * ne];
            z[k] = x;
        }
        for (I k = 0; k < ne; k++) {
            if (!p->live[k]) continue;
            const double d = G[k + k * ne];
            if (!(d >= 0)) return 1;
            const double sd = sqrt(d);
            double x = z[k] / sd;
            if (x > 38.0) x = 38.0;
            if (x < -38.0) x = -38.0;
            const double cdf = erfc(-x / root2) / 2, pdf = exp(-x * x / 2) / root2pi;
            v->sum += log(cdf);
            if (pdf < 1e-100) continue;
            const double a = pdf / cdf, gk = (a + x) * a / d, az = a / sd, *restrict uk = u + k * ns;
            for (I i = k + 1; i < ne; i++) {
                if (!p->live[i]) continue;
                const double c = G[i + k * ne], t = gk * c;
                z[i] += az * c;
                for (I j = k + 1; j <= i; j++) if (p->live[j]) G[i + j * ne] -= t * G[j + k * ne];
                double *restrict ui = u + i * ns;
                for (I l = 0; l < ns; l++) ui[l] -= t * uk[l];
            }
            for (I l = 0; l < ns; l++) bn[l] += az * uk[l];
            for (I j = 0; j < ns; j++) { const double t = gk * uk[j]; double *restrict c = Sn + j * ns; for (I i = 0; i < ns; i++) c[i] += t * uk[i]; }
            any = 1;
        }
    }
    v->S = Sn; v->Sn = S; v->b = bn; v->bn = b; v->any = any;
    return 0;
}

/* The same over the periods first .. last, oldest first: the logarithm of the distribution function.  work: PASS_WORK. */
static int pass(const group *g, int first, int last, I ns, I ne, double *work, double *out)
{
    passed v;
    start_pass(&v, work, ns, ne);
    for (int s = first; s <= last; s++) if (step(g + s, ns, ne, &v)) return 1;
    *out = v.sum;
    return 0;
}

/* skew_normal.gradient_ratio for the live variables of T periods of ne: psi(j) = density of w(j) at its bound times the distribution function of the others
 * given that, over the distribution function.  Lt (ns x ns x T), Mpt, qt (ns x ne x T), Et (ne x ne x T), zzt (ne x T): the groups as described above; C (Q x Q, Q = ne*T):
 * the covariance matrix of all the variables.  Given w(j) the covariances change by -C(:,j)*C(j,:)/C(j,j): up to the period of j that is one more state, which
 * does not change; from then on it is a change of the covariances with the states.  0; 1: a conditional variance is negative; 2: not a number; 4: no memory. */
int pydyn_csn_gradient_ss(int T, int ns_, int ne_, const double *Lt, const double *Mpt, const double *qt, const double *Et, const double *zzt, const double *C, const char *live,
                          double *psi)
{
    const I ns = ns_, ne = ne_, n1 = ns + 1, Q = ne * T;
    int first = 0, last = T - 1, ret = 0;
    double all;
    group *g = (group *)malloc(sizeof(group) * (size_t)(T + 1)), h;
    double *mem = (double *)malloc(sizeof(double) * (size_t)(n1 * n1 * T + 2 * PASS_WORK(n1, ne) + 2 * n1 * ne + ne * ne + ne + 2 * n1 + 8));
    char lv[256];
    if (!g || !mem || ne > 256) { free(g); free(mem); return g && mem ? 2 : 4; }
    double *L1 = mem, *w1 = L1 + n1 * n1 * T, *w2 = w1 + PASS_WORK(n1, ne), *M1 = w2 + PASS_WORK(n1, ne), *q1 = M1 + n1 * ne, *E1 = q1 + n1 * ne, *z1 = E1 + ne * ne,
           *mj = z1 + ne, *mn = mj + n1;
    memset(L1, 0, sizeof(double) * (size_t)(n1 * n1 * T));
    for (int s = 0; s < T; s++) {
        g[s].L = (double *)Lt + s * ns * ns; g[s].Mp = (double *)Mpt + s * ns * ne; g[s].q = (double *)qt + s * ns * ne; g[s].E = (double *)Et + s * ne * ne;
        g[s].zz = (double *)zzt + s * ne; g[s].live = (char *)live + s * ne; g[s].nlive = 0;
        for (I k = 0; k < ne; k++) g[s].nlive += g[s].live[k] != 0;
        double *l = L1 + s * n1 * n1;
        for (I j = 0; j < ns; j++) memcpy(l + j * n1, g[s].L + j * ns, sizeof(double) * (size_t)ns);
        l[n1 * n1 - 1] = 1.0;
    }
    memset(psi, 0, sizeof(double) * (size_t)Q);
    while (first < T && !g[first].nlive) first++;
    while (last > first && !g[last].nlive) last--;
    if (first == T) goto end;
    if (pass(g, first, last, ns, ne, w1, &all)) { ret = 1; goto end; }
    for (int sj = first; sj <= last && !ret; sj++) for (I kj = 0; kj < ne && !ret; kj++) {
        if (!g[sj].live[kj]) continue;
        const I j = sj * ne + kj;
        const double cjj = C[j + j * Q], zj = g[sj].zz[kj], *cj = C + j * Q;
        if (!(cjj > 0) || !isfinite(cjj)) { ret = 2; break; }
        passed v, x;
        start_pass(&v, w1, n1, ne);
        start_pass(&x, w2, ns, ne);
        for (int s = first; s <= last; s++) {
            const group *p = g + s;
            const I d = s <= sj ? n1 : ns;
            h.L = s <= sj ? L1 + s * n1 * n1 : p->L; h.Mp = M1; h.q = p->q; h.E = E1; h.zz = z1; h.live = p->live; h.nlive = p->nlive;
            if (s > sj) { mul(ns, ns, 1, p->L, mj, mn); memcpy(mj, mn, sizeof(double) * (size_t)ns); }
            if (p->nlive) {
                const double *c = cj + s * ne;
                for (I k = 0; k < ne; k++) {
                    const double r = c[k] / cjj;
                    z1[k] = p->zz[k] - r * zj;
                    for (I i = 0; i < ne; i++) E1[i + k * ne] = p->E[i + k * ne] - c[i] * r;
                    memcpy(M1 + k * d, p->Mp + k * ns, sizeof(double) * (size_t)ns);
                    if (s <= sj) {
                        M1[ns + k * d] = c[k];
                        memcpy(q1 + k * d, p->q + k * ns, sizeof(double) * (size_t)ns);
                        q1[ns + k * d] = r;
                    } else for (I i = 0; i < ns; i++) M1[i + k * d] -= r * mj[i];
                }
                if (s <= sj) h.q = q1;
                if (s == sj) { memcpy(lv, p->live, (size_t)ne); lv[kj] = 0; h.live = lv; h.nlive--; }
            }
            if (step(&h, d, ne, s <= sj ? &v : &x)) { ret = 1; break; }
            if (s == sj) {                                         /* from here on the states alone: S = [I, -m/cjj] * S * [I, -m/cjj]' */
                memcpy(mj, p->Mp + kj * ns, sizeof(double) * (size_t)ns);
                x.any = v.any; x.sum = v.sum;
                if (v.any) {
                    const double *a = v.S + ns * n1, saa = a[ns];
                    for (I k = 0; k < ns; k++) {
                        const double rk = mj[k] / cjj;
                        x.b[k] = v.b[k] - rk * v.b[ns];
                        for (I i = 0; i < ns; i++) { const double ri = mj[i] / cjj; x.S[i + k * ns] = v.S[i + k * n1] - ri * a[k] - rk * a[i] + ri * rk * saa; }
                    }
                }
            }
        }
        if (!ret) psi[j] = exp(x.sum - all - zj * zj / cjj / 2) / sqrt(2.0 * PI * cjj);
    }
end:
    free(g); free(mem);
    return ret;
}

/* Y (pp x smpl); a (n), P0 (n x n): the normal state in period 0 or, predicted, its prediction for period 1; B (n x ns) the columns of the
 * transition matrix that are not zero, st their numbers; z the observed variables; H; nseen, rows: missing data as in csn.c; mu_e (n), S_e (n x n) the mean
 * and the normal covariance of the shocks' effects; W (ne x n) = Gamma*Sigma of the shocks' effects, Ce (ne x ne) = Delta + Gamma*Sigma*Gamma', nu_e (ne): of the
 * skewness dimensions that matter.  lik (smpl) the log densities, qtop the largest number of dimensions kept.
 * Returns 0; 1: Dynare leaves the filter; 2: the general code has to run; 4: no memory. */
int pydyn_skewed_filter_ss(int pp_, int smpl, int n_, int ns_, int ne_, const double *Y, const double *a, const double *P0, const double *B, const int *st, const int *z_,
                           const double *H, int predicted, const int *nseen, const int *rows, const double *mu_e, const double *S_e, const double *W,
                           const double *Ce, const double *nu_e, double kalman_tol, int rescale, double prune_tol, double *lik, int *qtop)
{
    const I PP = pp_, n = n_, ns = ns_, ne = ne_;
    I pp = PP;
    const size_t per = (size_t)(ns * ns + 2 * ns * ne + ne * ne + ne + ns * ne), small = (size_t)(
        8 * ns * ns + 2 * n * ns + 7 * ns * pp + 7 * pp * pp + 4 * n + 6 * pp + 8 * ns + 8 * pp * ne + 5 * ns * ne + 4 * ne * ne + 12 * ne + 64);
    double *mem = (double *)malloc((per * (size_t)smpl + small) * sizeof(double)), *p = mem;
    char *flags = (char *)malloc((size_t)(ne * smpl) + 1);
    int *best = (int *)malloc(sizeof(int) * ((size_t)(ne * smpl) + 1));
    group *g = (group *)malloc(sizeof(group) * (size_t)(smpl + 1));
    int ret = 0, first = 0, ord_z[64];
    if (!mem || !flags || !g || !best || pp > 64) { free(mem); free(flags); free(g); free(best); return mem && flags && g && best ? 2 : 4; }
#define TAKE(name, count) double *name = p; p += (count)
    TAKE(m, n); TAKE(mf, ns); TAKE(Pf, ns * ns); TAKE(BP, n * ns); TAKE(dP, n); TAKE(Pss, ns * ns); TAKE(PZ, ns * pp); TAKE(Om, pp * pp); TAKE(C, pp * pp); TAKE(iO, pp * pp);
    TAKE(e, pp); TAKE(sd, pp); TAKE(we, pp); TAKE(Lo, pp * pp); TAKE(U, pp * ns); TAKE(K, ns * pp); TAKE(Bz, pp * ns); TAKE(Hs, pp * ns); TAKE(Hn, pp * ns); TAKE(h, pp * ne); TAKE(ih, pp * ne);
    TAKE(work, PASS_WORK(ns, ne)); TAKE(Cn, ne * ne); TAKE(xn, ne); TAKE(wn, 4 * ne + 1); TAKE(tmp, ns); TAKE(Bst, ns * ns); TAKE(f, n);
    TAKE(store, (I)per * smpl);
    double *mm = store + (I)(per - (size_t)(ns * ne)) * smpl;     /* cov(state, w) now: ns x (ne * smpl) */
    for (int t = 0; t < smpl; t++) {
        double *s = store + (I)(per - (size_t)(ns * ne)) * t;
        g[t].L = s; g[t].Mp = s + ns * ns; g[t].q = g[t].Mp + ns * ne; g[t].E = g[t].q + ns * ne; g[t].zz = g[t].E + ne * ne;
        g[t].live = flags + ne * t; g[t].nlive = 0;
    }
    memset(flags, 0, (size_t)(ne * smpl));
    for (I j = 0; j < ns; j++) for (I i = 0; i < ns; i++) Bst[i + j * ns] = B[st[i] + j * n];
    double konst = 0.0, last = 0.0, fresh = 0.0;                   /* last: the distribution function given the data of the period before */
    int kept_new = -1, q = 0;
    for (I i = 0; i < ns; i++) mf[i] = a[st[i]];
    for (I j = 0; j < ns; j++) for (I i = 0; i < ns; i++) Pf[i + j * ns] = P0[st[i] + st[j] * n];
    *qtop = 0;
    for (int t = 0; t < smpl; t++) {
        const int start = t == 0 && predicted;
        double bottom = last, top;
        pp = nseen ? nseen[t] : PP;
        for (I i = 0; i < pp; i++) ord_z[i] = z_[nseen ? rows[i + t * PP] : i];
        /* prediction: the mean and the variances of all the variables, the covariances of the states and the observed variables */
        if (start) {
            memcpy(m, a, sizeof(double) * (size_t)n);
            for (I i = 0; i < n; i++) dP[i] = P0[i + i * n];
            for (I j = 0; j < ns; j++) for (I i = 0; i < ns; i++) Pss[i + j * ns] = P0[st[i] + st[j] * n];
            for (I j = 0; j < pp; j++) for (I i = 0; i < ns; i++) PZ[i + j * ns] = P0[st[i] + ord_z[j] * n];
            for (I j = 0; j < pp; j++) for (I i = 0; i < pp; i++) Om[i + j * pp] = P0[ord_z[i] + ord_z[j] * n];
        } else {
            mul(n, ns, 1, B, mf, m);
            for (I i = 0; i < n; i++) m[i] += mu_e[i];
            mul(n, ns, ns, B, Pf, BP);
            for (I i = 0; i < n; i++) f[i] = dP[i] = 0.0;
            for (I l = 0; l < ns; l++) for (I i = 0; i < n; i++) { const double x = BP[i + l * n] * B[i + l * n]; dP[i] += x; f[i] += fabs(x); }
            for (I i = 0; i < n; i++) { dP[i] += S_e[i + i * n]; f[i] += fabs(S_e[i + i * n]); }
            for (I j = 0; j < ns; j++) for (I i = j; i < ns; i++) {
                double x = S_e[st[i] + st[j] * n];
                for (I l = 0; l < ns; l++) x += BP[st[i] + l * n] * B[st[j] + l * n];
                Pss[i + j * ns] = Pss[j + i * ns] = x;
            }
            for (I j = 0; j < pp; j++) {
                const I zj = ord_z[j];
                for (I i = 0; i < ns; i++) PZ[i + j * ns] = S_e[st[i] + zj * n];
                for (I i = 0; i < pp; i++) Om[i + j * pp] = S_e[ord_z[i] + zj * n];
                for (I l = 0; l < ns; l++) {
                    const double x = BP[zj + l * n];
                    for (I i = 0; i < ns; i++) PZ[i + j * ns] += x * Bst[i + l * ns];
                    for (I i = 0; i < pp; i++) Om[i + j * pp] += x * B[ord_z[i] + l * n];
                }
            }
            for (I j = 0; j < pp; j++) for (I i = 0; i < j; i++) Om[i + j * pp] = Om[j + i * pp] = 0.5 * (Om[i + j * pp] + Om[j + i * pp]);
        }
        double chk = 0.0;
        for (I i = 0; i < ns * ns; i++) chk += Pss[i] * 0.0;
        for (I i = 0; i < n; i++) chk += dP[i] * 0.0 + m[i] * 0.0;
        if (chk != 0.0) { ret = 2; goto end; }
        /* csn_prune_distribution: the variables whose correlations with the endogenous variables are all below prune_tol go */
        if (!start) {
            int dropped = 0, code = 0;
            group *now = g + t;
            for (I k = 0; k < ne; k++) now->live[k] = 1;
            now->nlive = (int)ne;
            q += (int)ne;
            if (q > *qtop) *qtop = q;
            if (prune_tol > 0) {
                /* 1/standard deviation; 0 for a constant (a variance that is a rounding error has no correlations) */
                for (I i = 0; i < n; i++) f[i] = dP[i] > 1e-14 * f[i] ? 1.0 / sqrt(dP[i]) : 0.0;
                for (int s = first; s < t; s++) for (I k = 0; k < ne; k++) {
                    if (!g[s].live[k]) continue;
                    const double *c = mm + (s * ne + k) * ns, bound = prune_tol * sqrt(fabs(g[s].E[k + k * ne]));
                    int *at = best + s * ne + k, keep = 0;
                    double cov = 0.0;
                    for (I l = 0; l < ns; l++) cov += c[l] * B[*at + l * n];
                    if (!(fabs(f[*at] * cov) < bound)) keep = 1;            /* the variable that kept it last time */
                    else {
                        for (I i = 0; i < n; i++) BP[i] = 0.0;     /* (BP is free here) */
                        for (I l = 0; l < ns; l++) for (I i = 0; i < n; i++) BP[i] += c[l] * B[i + l * n];
                        double w = -1.0;
                        for (I i = 0; i < n; i++) { const double x = fabs(BP[i] * f[i]); if (x > w) { w = x; *at = (int)i; } }
                        keep = !(w < bound);
                    }
                    if (!keep) { g[s].live[k] = 0; g[s].nlive--; q--; dropped = 1; }
                }
                for (I k = 0; k < ne; k++) {
                    const double bound = prune_tol * sqrt(fabs(Ce[k + k * ne]));
                    double w = -1.0;
                    for (I i = 0; i < n; i++) { const double x = fabs(W[k + i * ne] * f[i]); if (x > w) { w = x; best[t * ne + k] = (int)i; } }
                    if (w < bound) { now->live[k] = 0; now->nlive--; q--; }
                }
            }
            while (first < t && !g[first].nlive) first++;
            if (dropped && pass(g, first, t - 1, ns, ne, work, &bottom)) { ret = 1; goto end; }
            for (I k = 0; k < ne; k++) code = 2 * (code & 0xffffff) + now->live[k];
            if (code != kept_new || ne > 24) {
                I c = 0;
                for (I j = 0; j < ne; j++) if (now->live[j]) { I o = 0; for (I i = 0; i < ne; i++) if (now->live[i]) Cn[o++ + c * now->nlive] = Ce[i + j * ne]; xn[c++] = 0.0 - nu_e[j]; }
                fresh = 0.0;
                if (c && pydyn_mendell_elston(c, xn, Cn, 6.0, 38.0, 1, wn, &fresh)) { ret = 1; goto end; }
                kept_new = code;
            }
            bottom += fresh;
            for (I k = 0; k < ne; k++) now->zz[k] = 0.0 - nu_e[k];
            memcpy(now->E, Ce, sizeof(double) * (size_t)(ne * ne));
            memset(now->q, 0, sizeof(double) * (size_t)(ns * ne));
            for (I k = 0; k < ne; k++) for (I i = 0; i < ns; i++) now->Mp[i + k * ns] = W[k + st[i] * ne];
        }
        if (pp == 0) {                                             /* nothing observed: the prediction is the state of knowledge */
            lik[t] = 0.0;
            for (I i = 0; i < ns; i++) mf[i] = m[st[i]];
            memcpy(Pf, Pss, sizeof(double) * (size_t)(ns * ns));
            memcpy(g[t].L, Bst, sizeof(double) * (size_t)(ns * ns));
            last = bottom;
            if (!start) goto covariances;
            continue;
        }
        /* the Gaussian part (as csn.c) */
        for (I j = 0; j < pp; j++) {
            const I rj = nseen ? rows[j + t * PP] : j;
            e[j] = Y[rj + t * PP] - m[ord_z[j]];
            for (I i = 0; i < pp; i++) Om[i + j * pp] += H[(nseen ? rows[i + t * PP] : i) + rj * PP];
        }
        konst = -0.5 * (double)pp * log(2.0 * PI);
        double rc = 0.0, det = 0.0, logdet;
        int plain = !rescale;
        for (I i = 0; i < pp * pp; i++) if (!isfinite(Om[i])) { ret = 2; goto end; }
#define IDR(M, X) (pp == 1 ? (rc = (M)[0] != 0.0 ? 1.0 : 0.0, det = (M)[0], (X)[0] = 1.0 / (M)[0], 1) : pydyn_ola_inv_det_rcond((int)pp, M, 1, 0, &rc, &det, X))
        if (plain) {
            const int r = IDR(Om, iO);
            if (rc < kalman_tol) plain = 0;
            else if (r != 1) { ret = 2; goto end; }
        }
        if (!plain) {
            int bad = 0;
            for (I i = 0; i < pp; i++) { bad |= Om[i + i * pp] < kalman_tol; sd[i] = sqrt(Om[i + i * pp]); }
            if (bad) { ret = 1; goto end; }
            for (I j = 0; j < pp; j++) for (I i = 0; i < pp; i++) C[i + j * pp] = Om[i + j * pp] / (sd[i] * sd[j]);
            for (I i = 0; i < pp * pp; i++) if (!isfinite(C[i])) { ret = 2; goto end; }
            const int r = IDR(C, iO);
            if (rc < kalman_tol) { ret = 1; goto end; }
            if (r != 1) { ret = 2; goto end; }
        }
        /* The update with the Cholesky factor of Omega: the differences below are those of  P - U'U,  U = L^-1 * Z * P.  With a large initial variance the
         * explicit inverse (above, for Dynare's test of the condition only) loses digits. */
        if (chol(pp, Om, Lo)) { ret = 1; goto end; }
        logdet = 0.0;
        for (I i = 0; i < pp; i++) logdet -= 2 * log(Lo[i + i * pp]);
        forward(pp, 1, Lo, e, we);
        for (I j = 0; j < ns; j++) for (I i = 0; i < pp; i++) U[i + j * pp] = PZ[j + i * ns];
        forward(pp, ns, Lo, U, U);
        backward(pp, ns, Lo, U, Hn);
        for (I j = 0; j < pp; j++) for (I i = 0; i < ns; i++) K[i + j * ns] = Hn[j + i * pp];
        for (I i = 0; i < ns; i++) mf[i] = m[st[i]] + dot(pp, U + i * pp, we);
        for (I j = 0; j < ns; j++) for (I i = j; i < ns; i++) Pf[i + j * ns] = Pf[j + i * ns] = Pss[i + j * ns] - dot(pp, U + i * pp, U + j * pp);
        for (I l = 0; l < ns; l++) for (I k = 0; k < pp; k++) Bz[k + l * pp] = B[ord_z[k] + l * n];
        /* the state after the period given the one before it and the observations */
        mul(ns, pp, ns, K, Bz, g[t].L);
        for (I i = 0; i < ns * ns; i++) g[t].L[i] = Bst[i] - g[t].L[i];
        if (!start) {
            group *now = g + t;
            for (I k = 0; k < ne; k++) for (I i = 0; i < pp; i++) h[i + k * pp] = W[k + ord_z[i] * ne];
            forward(pp, ne, Lo, h, h);
            backward(pp, ne, Lo, h, ih);
            for (I k = 0; k < ne; k++) {
                now->zz[k] += dot(pp, h + k * pp, we);
                for (I j = 0; j < ne; j++) now->E[j + k * ne] -= dot(pp, h + j * pp, h + k * pp);
                for (I l = 0; l < ns; l++) now->Mp[l + k * ns] -= dot(pp, U + l * pp, h + k * pp);
                for (I l = 0; l < ns; l++) now->q[l + k * ns] = dot(pp, Bz + l * pp, ih + k * pp);
            }
        }
        /* what the observations of the period say about the w of the periods before */
        memcpy(Hs, Bz, sizeof(double) * (size_t)(pp * ns));
        for (int s = t - 1; s >= first; s--) {
            group *o = g + s;
            mul(pp, ns, ns, Hs, o->L, Hn);
            if (o->nlive) {
                mul(pp, ns, ne, Hs, o->Mp, h);
                forward(pp, ne, Lo, h, h);
                backward(pp, ne, Lo, h, ih);
                for (I k = 0; k < ne; k++) {
                    if (!o->live[k]) continue;
                    o->zz[k] += dot(pp, h + k * pp, we);
                    for (I j = 0; j < ne; j++) o->E[j + k * ne] -= dot(pp, h + j * pp, h + k * pp);
                    for (I l = 0; l < ns; l++) o->q[l + k * ns] += dot(pp, Hn + l * pp, ih + k * pp);
                }
            }
            double *x = Hs; Hs = Hn; Hn = x;
        }
        if (pass(g, first, t, ns, ne, work, &top)) { ret = 1; goto end; }
        lik[t] = top - bottom + (konst - 0.5 * logdet - 0.5 * dot(pp, we, we));
        last = top;
covariances:
        for (int s = first; s < t; s++) for (I k = 0; k < ne; k++) {
            if (!g[s].live[k]) continue;
            double *c = mm + (s * ne + k) * ns;
            mul(ns, ns, 1, g[t].L, c, tmp);
            memcpy(c, tmp, sizeof(double) * (size_t)ns);
        }
        if (!start) memcpy(mm + t * ne * ns, g[t].Mp, sizeof(double) * (size_t)(ns * ne));
    }
end:
    free(mem); free(flags); free(g); free(best);
    return ret;
}
