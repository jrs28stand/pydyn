/* Elementwise C-library (libm) elementary functions over a double array, for pydyn.expr's array path: the same glibc function
 * the Python ``math`` module calls for one float (and Octave calls), evaluated in a compiled loop instead of a Python loop.
 *
 * Every element is computed by a call through a function pointer to the scalar libm function (no inlining, no builtin
 * expansion, no vector libm variants; the library is built without -ffast-math).  The return value counts the elements for
 * which Python's ``math`` function raises (ValueError / OverflowError): a NaN result for a non-NaN argument, or an infinite
 * result for a finite argument.  The callers handle those elements as the Python code does. */
#include <math.h>
#include <stdint.h>

static double (*const LIBM_FN[])(double) = {
    exp, log, log10, log2, cbrt, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh, erf, erfc, log1p, expm1,
};
#define N_LIBM_FN ((int)(sizeof(LIBM_FN) / sizeof(LIBM_FN[0])))

int64_t pydyn_libm_vec(int fn, int64_t n, const double *x, double *out)
{
    if (fn < 0 || fn >= N_LIBM_FN) return -1;
    double (*volatile f)(double) = LIBM_FN[fn];     /* volatile: the call stays an indirect call of the scalar function */
    int64_t bad = 0;
    int keep_nan = fn == 1 || fn == 2 || fn == 3;   /* log, log10, log2: Python's m_log* return a NaN argument unchanged (a signalling
                                                      NaN keeps its payload and quiet bit, which libm would set) */
    for (int64_t i = 0; i < n; i++) {
        double v = x[i], r = f(v);
        if (keep_nan && isnan(v)) r = v;
        out[i] = r;
        bad += (isnan(r) && !isnan(v)) || (isinf(r) && isfinite(v));
    }
    return bad;
}

/* The C library's pow of every pair (x[i], y[i * ystride]) (ystride 0: one exponent), as Python's ``math.pow`` evaluates it.
 * The return value counts the pairs for which ``math.pow`` raises (ValueError / OverflowError): a NaN result for non-NaN
 * arguments, or an infinite result for finite arguments. */
int64_t pydyn_pow_vec(int64_t n, const double *x, const double *y, int64_t ystride, double *out)
{
    double (*volatile f)(double, double) = pow;
    int64_t bad = 0;
    for (int64_t i = 0; i < n; i++) {
        double a = x[i], b = y[i * ystride], r = f(a, b);
        out[i] = r;
        bad += (isnan(r) && !isnan(a) && !isnan(b)) || (isinf(r) && isfinite(a) && isfinite(b));
    }
    return bad;
}
