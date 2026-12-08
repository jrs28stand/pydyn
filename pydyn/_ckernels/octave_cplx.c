/* This file is part of pydyn.
 *
 * Scalar complex arithmetic as Octave 8.4 performs it (liboctave's std::complex<double>, compiled by GCC against glibc):
 * the C library's clog/cexp/csqrt/cpow/cabs/pow, libgcc's complex multiplication and division (__muldc3, __divdc3, which
 * GCC calls for double _Complex operands), and the algorithms of libstdc++'s std::pow overloads that Octave's xpow calls.
 * Used by pydyn.octave_complex to evaluate model code where Octave's result is complex (complex steady states and
 * Jacobians of rejected parameter vectors), so that Dynare's error codes and penalties are reproduced.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
 * GNU General Public License (file LICENSE) for details.
 */
#include <complex.h>
#include <math.h>

static double _Complex mk(double re, double im)
{
    double _Complex z;
    __real__ z = re;
    __imag__ z = im;
    return z;
}

static void put(double _Complex z, double *out)
{
    out[0] = __real__ z;
    out[1] = __imag__ z;
}

/* (a + bi) * (c + di): GCC's inline product with the __muldc3 fallback (std::complex<double>::operator*=) */
void pydyn_oc_mul(double a, double b, double c, double d, double *out)
{
    volatile double _Complex x = mk(a, b), y = mk(c, d);
    put(x * y, out);
}

/* (a + bi) / (c + di): libgcc's __divdc3 (std::complex<double>::operator/=, also double / complex) */
void pydyn_oc_div(double a, double b, double c, double d, double *out)
{
    volatile double _Complex x = mk(a, b), y = mk(c, d);
    put(x / y, out);
}

void pydyn_oc_log(double a, double b, double *out) { put(clog(mk(a, b)), out); }
void pydyn_oc_exp(double a, double b, double *out) { put(cexp(mk(a, b)), out); }
void pydyn_oc_sqrt(double a, double b, double *out) { put(csqrt(mk(a, b)), out); }
double pydyn_oc_abs(double a, double b) { return cabs(mk(a, b)); }
double pydyn_oc_pow_rr(double x, double y) { return pow(x, y); }
double pydyn_oc_log_r(double x) { return log(x); }
double pydyn_oc_exp_r(double x) { return exp(x); }

/* std::pow(complex<double>, complex<double>): __builtin_cpow */
void pydyn_oc_pow_cc(double a, double b, double c, double d, double *out)
{
    put(cpow(mk(a, b), mk(c, d)), out);
}

/* std::pow(const complex<double>&, const double&) of libstdc++ */
void pydyn_oc_pow_cr(double a, double b, double y, double *out)
{
    if (b == 0.0 && a > 0.0) { out[0] = pow(a, y); out[1] = 0.0; return; }
    double _Complex t = clog(mk(a, b));
    double rho = exp(y * __real__ t), theta = y * __imag__ t;
    out[0] = rho * cos(theta);
    out[1] = rho * sin(theta);
}

/* std::pow(const complex<double>&, int) of libstdc++ (__complex_pow_unsigned; 1 / z^|n| for n < 0) */
void pydyn_oc_pow_ci(double a, double b, int n, double *out)
{
    unsigned u = n < 0 ? -(unsigned)n : (unsigned)n;
    volatile double _Complex x = mk(a, b);
    volatile double _Complex y = (u % 2) ? x : mk(1.0, 0.0);
    while (u >>= 1) {
        x = x * x;
        if (u % 2) y = y * x;
    }
    if (n < 0) {
        volatile double _Complex one = mk(1.0, 0.0);
        y = one / y;
    }
    put(y, out);
}

/* std::pow(const double&, const complex<double>&) of libstdc++ */
void pydyn_oc_pow_rc(double x, double c, double d, double *out)
{
    if (x > 0.0) {
        double rho = pow(x, c), theta = d * log(x);
        out[0] = rho * cos(theta);
        out[1] = rho * sin(theta);
        return;
    }
    put(cpow(mk(x, 0.0), mk(c, d)), out);
}
