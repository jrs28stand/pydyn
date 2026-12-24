/* Sparse LU factorisation for the Newton steps of stacked problems (pydyn/stacked_lu.py).  The columns are eliminated in the order the
 * caller gives; the rows are chosen by partial pivoting on the scaled matrix (each row by its largest entry).  Gilbert and Peierls'
 * left-looking method: column k is solved with the columns of L found by a depth-first search, so the work is proportional to the
 * multiplications done; Eisenstat and Liu's pruning shortens the searches.
 *
 * Row singletons (an equation with one unknown left) are taken out first, as UMFPACK does: they need no elimination.
 *
 * pydyn_slu_refactor repeats the elimination for another matrix of the same pattern with the pivots of the last one, and gives up where
 * a pivot has become smaller than tol times the largest candidate of its column (UMFPACK's own rule for a pivot, with tol = 0.1). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t n, m, npeel;        /* unknowns, those left after the singletons, singletons */
    int32_t *prow, *pcol, *q;   /* the singletons (equation, unknown) in their order; the order of the other columns */
    int64_t *Lp, *Up;           /* column pointers */
    int32_t *Li, *Ui;           /* L: rows (positions in the pivot sequence once complete); U: columns in the order of the updates */
    double *Lx, *Ux, *D;        /* L without its unit diagonal, U without its diagonal, the pivots */
    int64_t capL, capU;
    int32_t *piv, *pinv;        /* the row that is pivot k; the position of a row (-1: none yet, -2: a singleton's) */
    double *Pd, *x, *r;         /* pivots of the singletons; work; row scales (1 / largest entry) */
    int32_t *w;
} slu_t;

void pydyn_slu_free(slu_t *f)
{
    if (!f) return;
    free(f->prow); free(f->pcol); free(f->q); free(f->Lp); free(f->Up); free(f->Li); free(f->Ui); free(f->Lx); free(f->Ux); free(f->D);
    free(f->piv); free(f->pinv); free(f->Pd); free(f->x); free(f->r); free(f->w);
    free(f);
}

static int grow(int32_t **i, double **x, int64_t *cap, int64_t need)
{
    if (need <= *cap) return 0;
    int64_t c = *cap + *cap / 2 + need;
    int32_t *i2 = realloc(*i, c * sizeof(int32_t));
    if (!i2) return 1;
    *i = i2;
    double *x2 = realloc(*x, c * sizeof(double));
    if (!x2) return 1;
    *x = x2;
    *cap = c;
    return 0;
}

/* The row singletons of the matrix, in an order in which each is an equation with one unknown left; their number, or -1 (memory). */
int32_t pydyn_slu_peel(int32_t n, const int32_t *Ap, const int32_t *Ai, const double *Ax, int32_t *prow, int32_t *pcol)
{
    int32_t *cnt = calloc((size_t)n + 1, sizeof(int32_t)), *left = calloc((size_t)n + 1, sizeof(int32_t));
    char *cdone = calloc((size_t)n + 1, 1);
    int32_t done = 0, tail = 0;
    if (!cnt || !left || !cdone) { free(cnt); free(left); free(cdone); return -1; }
    for (int32_t j = 0; j < n; j++) for (int32_t p = Ap[j]; p < Ap[j + 1]; p++) { cnt[Ai[p]]++; left[Ai[p]] ^= j; }   /* left: exclusive or of the unknowns */
    for (int32_t i = 0; i < n; i++) if (cnt[i] == 1) prow[tail++] = i;
    for (int32_t h = 0; h < tail; h++) {
        int32_t i = prow[h], j = left[i], p;
        if (cnt[i] != 1 || cdone[j]) continue;
        for (p = Ap[j]; Ai[p] != i; p++) ;
        if (Ax[p] == 0.0 || !isfinite(Ax[p])) continue;
        cdone[j] = 1;
        prow[done] = i; pcol[done++] = j;                      /* done <= h: entries already read */
        for (p = Ap[j]; p < Ap[j + 1]; p++) { int32_t r = Ai[p]; left[r] ^= j; if (--cnt[r] == 1) prow[tail++] = r; }
    }
    free(cnt); free(left); free(cdone);
    return done;
}

static void row_scales(slu_t *f, const int32_t *Ap, const int32_t *Ai, const double *Ax)
{
    double *r = f->r;
    memset(r, 0, f->n * sizeof(double));
    for (int32_t k = 0; k < f->m; k++) for (int32_t p = Ap[f->q[k]]; p < Ap[f->q[k] + 1]; p++) { double a = fabs(Ax[p]); if (a > r[Ai[p]]) r[Ai[p]] = a; }
    for (int32_t i = 0; i < f->n; i++) r[i] = r[i] > 0.0 ? 1.0 / r[i] : 1.0;
}

/* The pivots of the singletons; 1 where one is zero or not finite. */
static int singleton_pivots(slu_t *f, const int32_t *Ap, const int32_t *Ai, const double *Ax)
{
    for (int32_t h = 0; h < f->npeel; h++) {
        int32_t p = Ap[f->pcol[h]];
        while (Ai[p] != f->prow[h]) p++;
        f->Pd[h] = Ax[p];
        if (Ax[p] == 0.0 || !isfinite(Ax[p])) return 1;
    }
    return 0;
}

/* status: 0, 1 (a column without a usable pivot), 2 (memory) */
slu_t *pydyn_slu_factor(int32_t n, const int32_t *Ap, const int32_t *Ai, const double *Ax, int32_t npeel, const int32_t *prow, const int32_t *pcol,
                        const int32_t *q, int32_t *status)
{
    slu_t *f = calloc(1, sizeof(slu_t));
    int32_t m = n - npeel, *pend = NULL;
    size_t s = (size_t)n + 1;
    *status = 2;
    if (!f) return NULL;
    f->n = n; f->m = m; f->npeel = npeel; f->capL = f->capU = 3 * (int64_t)Ap[n] + n + 1;
    f->prow = malloc(s * sizeof(int32_t)); f->pcol = malloc(s * sizeof(int32_t)); f->q = malloc(s * sizeof(int32_t));
    f->Lp = malloc(s * sizeof(int64_t)); f->Up = malloc(s * sizeof(int64_t));
    f->Li = malloc(f->capL * sizeof(int32_t)); f->Lx = malloc(f->capL * sizeof(double));
    f->Ui = malloc(f->capU * sizeof(int32_t)); f->Ux = malloc(f->capU * sizeof(double));
    f->D = malloc(s * sizeof(double)); f->piv = malloc(s * sizeof(int32_t)); f->pinv = malloc(s * sizeof(int32_t));
    f->Pd = malloc(s * sizeof(double)); f->x = calloc(s, sizeof(double)); f->r = malloc(s * sizeof(double)); f->w = malloc(4 * s * sizeof(int32_t));
    pend = malloc(s * sizeof(int32_t));                                 /* the part of a column of L that the searches go through */
    if (!f->prow || !f->pcol || !f->q || !f->Lp || !f->Up || !f->Li || !f->Lx || !f->Ui || !f->Ux || !f->D || !f->piv || !f->pinv || !f->Pd || !f->x
        || !f->r || !f->w || !pend) goto fail;
    memcpy(f->prow, prow, npeel * sizeof(int32_t)); memcpy(f->pcol, pcol, npeel * sizeof(int32_t)); memcpy(f->q, q, m * sizeof(int32_t));
    double *x = f->x;
    int32_t *mark = f->w, *stack = f->w + s, *pos = f->w + 2 * s, *topo = f->w + 3 * s;
    for (int32_t i = 0; i < n; i++) { f->pinv[i] = -1; mark[i] = -1; }
    for (int32_t h = 0; h < npeel; h++) f->pinv[prow[h]] = -2;
    *status = 1;
    if (singleton_pivots(f, Ap, Ai, Ax)) goto fail;
    row_scales(f, Ap, Ai, Ax);
    int64_t nl = 0, nu = 0;
    for (int32_t k = 0; k < m; k++) {
        const int32_t p0 = Ap[q[k]], p1 = Ap[q[k] + 1];
        f->Lp[k] = nl; f->Up[k] = nu;
        if (grow(&f->Li, &f->Lx, &f->capL, nl + m - k) || grow(&f->Ui, &f->Ux, &f->capU, nu + k)) { *status = 2; goto fail; }
        int32_t top = m, *Li = f->Li;
        double *Lx = f->Lx;
        for (int32_t p = p0; p < p1; p++) {
            int32_t i = Ai[p], c = f->pinv[i], head = 0;
            if (mark[i] == k) continue;
            mark[i] = k;
            if (c < 0) { Li[nl++] = i; continue; }
            stack[0] = c; pos[0] = 0;
            while (head >= 0) {
                int64_t a = f->Lp[c = stack[head]], e = a + pend[c], t = a + pos[head];
                int down = 0;
                for (; t < e; t++) {
                    int32_t r = Li[t], d;
                    if (mark[r] == k) continue;
                    mark[r] = k;
                    d = f->pinv[r];
                    if (d < 0) { Li[nl++] = r; continue; }
                    pos[head] = (int32_t)(t + 1 - a);
                    stack[++head] = d; pos[head] = 0; down = 1;
                    break;
                }
                if (!down) { topo[--top] = c; head--; }
            }
        }
        for (int32_t p = p0; p < p1; p++) x[Ai[p]] += Ax[p];
        for (int32_t t = top; t < m; t++) {
            int32_t c = topo[t], r = f->piv[c];
            double u = x[r];
            x[r] = 0.0;
            f->Ui[nu] = c; f->Ux[nu++] = u;
            if (u != 0.0) for (int64_t h = f->Lp[c]; h < f->Lp[c + 1]; h++) x[Li[h]] -= u * Lx[h];
        }
        double big = 0.0, d;
        int64_t at = -1;
        int bad = 0;
        for (int64_t h = f->Lp[k]; h < nl; h++) { double a = fabs(x[Li[h]]) * f->r[Li[h]]; if (a > big) { big = a; at = h; } bad |= !isfinite(a); }
        if (at < 0 || bad) goto fail;
        int32_t r = Li[at];
        d = x[r];
        Li[at] = Li[--nl];
        f->D[k] = d; f->piv[k] = r; f->pinv[r] = k; x[r] = 0.0;
        for (int64_t h = f->Lp[k]; h < nl; h++) { Lx[h] = x[Li[h]] / d; x[Li[h]] = 0.0; }
        f->Lp[k + 1] = nl;
        pend[k] = (int32_t)(nl - f->Lp[k]);
        /* pruning: once row r (pivot k) is in column c of L and column k has an entry in row c of U, what else c reaches is reached through k */
        for (int64_t t = f->Up[k]; t < nu; t++) {
            int32_t c = f->Ui[t];
            int64_t a = f->Lp[c], b = f->Lp[c + 1], h;
            if (pend[c] != (int32_t)(b - a)) continue;
            for (h = a; h < b && Li[h] != r; h++) ;
            if (h == b) continue;
            while (a < b) {
                if (f->pinv[Li[a]] >= 0) { a++; continue; }
                b--;
                int32_t ti = Li[a]; double tx = Lx[a];
                Li[a] = Li[b]; Li[b] = ti; Lx[a] = Lx[b]; Lx[b] = tx;
            }
            pend[c] = (int32_t)(a - f->Lp[c]);
        }
    }
    f->Lp[m] = nl; f->Up[m] = nu;
    for (int64_t h = 0; h < nl; h++) f->Li[h] = f->pinv[f->Li[h]];
    free(pend);
    *status = 0;
    return f;
fail:
    free(pend);
    pydyn_slu_free(f);
    return NULL;
}

/* 0; 1 where a pivot fails the test (the factors are then unusable: factorise again) */
int32_t pydyn_slu_refactor(slu_t *f, const int32_t *Ap, const int32_t *Ai, const double *Ax, double tol)
{
    double *x = f->x, *Lx = f->Lx, *Ux = f->Ux;
    const int32_t *Li = f->Li, *Ui = f->Ui;
    if (singleton_pivots(f, Ap, Ai, Ax)) return 1;
    row_scales(f, Ap, Ai, Ax);
    for (int32_t k = 0; k < f->m; k++) {
        for (int32_t p = Ap[f->q[k]]; p < Ap[f->q[k] + 1]; p++) x[f->pinv[Ai[p]]] += Ax[p];
        for (int64_t t = f->Up[k]; t < f->Up[k + 1]; t++) {
            int32_t c = Ui[t];
            double u = x[c];
            x[c] = 0.0; Ux[t] = u;
            if (u != 0.0) for (int64_t h = f->Lp[c]; h < f->Lp[c + 1]; h++) x[Li[h]] -= u * Lx[h];
        }
        double d = x[k], a = fabs(d) * f->r[f->piv[k]], big = a;
        x[k] = 0.0;
        for (int64_t h = f->Lp[k]; h < f->Lp[k + 1]; h++) {
            double v = x[Li[h]], s = fabs(v) * f->r[f->piv[Li[h]]];
            x[Li[h]] = 0.0; Lx[h] = v / d;
            if (!(s <= big)) big = s;
        }
        f->D[k] = d;
        if (!(a > 0.0) || !(a >= tol * big) || !isfinite(big)) return 1;
    }
    return 0;
}

/* x = A \ b.  Ap, Ai, Ax: the matrix that was factorised (the columns of the singletons are read from it). */
void pydyn_slu_solve(slu_t *f, const int32_t *Ap, const int32_t *Ai, const double *Ax, const double *b, double *x)
{
    int32_t m = f->m;
    double *w = f->x, *y = f->r;                        /* the row scales are not needed any more */
    memcpy(w, b, f->n * sizeof(double));
    for (int32_t h = 0; h < f->npeel; h++) {
        int32_t j = f->pcol[h];
        double v = x[j] = w[f->prow[h]] / f->Pd[h];
        if (v != 0.0) for (int32_t p = Ap[j]; p < Ap[j + 1]; p++) w[Ai[p]] -= v * Ax[p];
    }
    for (int32_t k = 0; k < m; k++) y[k] = w[f->piv[k]];
    for (int32_t k = 0; k < m; k++) { double v = y[k]; if (v != 0.0) for (int64_t h = f->Lp[k]; h < f->Lp[k + 1]; h++) y[f->Li[h]] -= v * f->Lx[h]; }
    for (int32_t k = m - 1; k >= 0; k--) {
        double v = y[k] /= f->D[k];
        if (v != 0.0) for (int64_t h = f->Up[k]; h < f->Up[k + 1]; h++) y[f->Ui[h]] -= v * f->Ux[h];
    }
    for (int32_t k = 0; k < m; k++) x[f->q[k]] = y[k];
    memset(w, 0, f->n * sizeof(double));
}

/* out: entries of L and U, multiplications of the elimination; ratio: smallest over largest pivot of the scaled matrix (call it before a solve) */
void pydyn_slu_info(const slu_t *f, double *out, double *ratio)
{
    double lo = INFINITY, hi = 0.0, flops = 0.0;
    for (int32_t k = 0; k < f->m; k++) { double a = fabs(f->D[k]) * f->r[f->piv[k]]; if (a < lo) lo = a; if (a > hi) hi = a; }
    for (int64_t t = 0; t < f->Up[f->m]; t++) flops += (double)(f->Lp[f->Ui[t] + 1] - f->Lp[f->Ui[t]]);
    out[0] = (double)(f->Lp[f->m] + f->Up[f->m]); out[1] = flops;
    *ratio = f->m ? lo / hi : 1.0;
}

/* The two long loops of dmperm (pydyn/steady.py, _cs_maxtrans and _cs_scc, statement for statement), a port of CSparse's cs_maxtrans.c,
 * cs_scc.c and cs_dfs.c (Copyright (c) 2006-2022, Timothy A. Davis, LGPL-2.1-or-later). */
int32_t pydyn_cs_augment(int32_t cm, int32_t cn, const int32_t *Cp, const int32_t *Ci, int32_t *jm)
{
    int32_t *w = malloc((5 * (size_t)cn + 5) * sizeof(int32_t));
    if (!w) return 1;
    int32_t *cheap = w + cn, *js = cheap + cn, *is = js + cn, *ps = is + cn;
    for (int32_t i = 0; i < cm; i++) jm[i] = -1;
    for (int32_t j = 0; j < cn; j++) { w[j] = -1; cheap[j] = Cp[j]; }
    for (int32_t k = 0; k < cn; k++) {
        int32_t found = 0, i = -1, head = 0, p;
        js[0] = k;
        while (head >= 0) {
            int32_t j = js[head];
            if (w[j] != k) {
                w[j] = k;
                for (p = cheap[j]; p < Cp[j + 1] && !found; p++) { i = Ci[p]; found = jm[i] == -1; }
                cheap[j] = p;
                if (found) { is[head] = i; break; }
                ps[head] = Cp[j];
            }
            for (p = ps[head]; p < Cp[j + 1]; p++) {
                i = Ci[p];
                if (w[jm[i]] == k) continue;
                ps[head] = p + 1;
                is[head] = i;
                js[++head] = jm[i];
                break;
            }
            if (p == Cp[j + 1]) head--;
        }
        if (found) for (p = head; p >= 0; p--) jm[is[p]] = js[p];
    }
    free(w);
    return 0;
}

static int32_t dfs(int32_t j, const int32_t *Gp, const int32_t *Gi, char *marked, int32_t top, int32_t *out, int32_t *st, int32_t *ps)
{
    int32_t head = 0;
    st[0] = j;
    while (head >= 0) {
        int32_t q;
        j = st[head];
        if (!marked[j]) { marked[j] = 1; ps[head] = Gp[j]; }
        for (q = ps[head]; q < Gp[j + 1] && marked[Gi[q]]; q++) ;
        if (q < Gp[j + 1]) { ps[head] = q; st[++head] = Gi[q]; }
        else { head--; out[--top] = j; }
    }
    return top;
}

/* p (n) and r (n + 1); the number of blocks, or -1 (memory) */
int32_t pydyn_cs_scc(int32_t n, const int32_t *Ap, const int32_t *Ai, const int32_t *ATp, const int32_t *ATi, int32_t *p, int32_t *r)
{
    int32_t *w = malloc((5 * (size_t)n + 5) * sizeof(int32_t)), nb = n, top = n;
    char *marked = calloc((size_t)n + 1, 1);
    if (!w || !marked) { free(w); free(marked); return -1; }
    int32_t *st = w, *ps = st + n + 1, *fin = ps + n + 1, *blk = fin + n + 1, *rc = blk + n + 1;
    for (int32_t i = 0; i < n; i++) if (!marked[i]) top = dfs(i, Ap, Ai, marked, top, fin, st, ps);
    memset(marked, 0, (size_t)n + 1);
    top = n;
    for (int32_t k = 0; k < n; k++) {
        if (marked[fin[k]]) continue;
        r[nb--] = top;
        top = dfs(fin[k], ATp, ATi, marked, top, p, st, ps);
    }
    r[nb] = 0;
    for (int32_t k = nb; k <= n; k++) r[k - nb] = r[k];
    nb = n - nb;
    for (int32_t b = 0; b < nb; b++) { rc[b] = r[b]; for (int32_t k = r[b]; k < r[b + 1]; k++) blk[p[k]] = b; }
    for (int32_t i = 0; i < n; i++) p[rc[blk[i]]++] = i;
    free(w); free(marked);
    return nb;
}
