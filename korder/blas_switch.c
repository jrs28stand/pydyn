/* This file is part of pydyn.  Copyright (C) 2026; GPL-3.0-or-later.
 *
 * The BLAS and LAPACK routines of the k-order library behind a table.  korder/build.sh renames the calls in the compiled files from dgemm_
 * to pydyn_blas_dgemm and so on; each is a jump through the table, which holds the routines the library is linked with (the reference BLAS
 * and LAPACK: Octave mode needs their bits) until pydyn_blas_select points it to others with the same interface (32-bit integers). */
#include <stddef.h>
#define ROUTINES(X) \
  X(daxpy) X(dcopy) X(ddot) X(dgecon) X(dgees) X(dgemm) X(dgemv) X(dger) X(dgesdd) X(dgesvd) X(dgetrf) X(dgetrs) X(dgges) X(dpocon) X(dpotrf) \
  X(dpotrs) X(dscal) X(dsyevr) X(dtrcon) X(dtrexc) X(dtrmv) X(dtrsv) X(dtrsyl) X(dtrtrs)

#if defined(__x86_64__)
# define JUMP(f) "jmp *pydyn_blas_ptr_" #f "(%rip)\n"
#elif defined(__aarch64__)
# define JUMP(f) "adrp x16, pydyn_blas_ptr_" #f "\nldr x16, [x16, :lo12:pydyn_blas_ptr_" #f "]\nbr x16\n"
#else
# error "korder/blas_switch.c: no jump for this processor"
#endif

#define ONE(f) \
  extern void f##_(void); \
  __attribute__((visibility("hidden"))) void (*pydyn_blas_ptr_##f)(void) = f##_; \
  __asm__(".text\n.globl pydyn_blas_" #f "\n.hidden pydyn_blas_" #f "\n.type pydyn_blas_" #f ",%function\npydyn_blas_" #f ":\n" JUMP(f));
ROUTINES(ONE)

#define NAME(f) #f " "
const char* pydyn_blas_names(void) { return ROUTINES(NAME); }

/* table: the routines in the order of pydyn_blas_names, or NULL for those the library is linked with */
void pydyn_blas_select(void (**table)(void))
{
#define SET(f) pydyn_blas_ptr_##f = table ? *table++ : f##_;
  ROUTINES(SET)
}
