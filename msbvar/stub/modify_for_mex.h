/* Stands in for Dynare's mex/sources/ms-sbvar/modify_for_mex.h when the programs are built without MATLAB or Octave: the memory functions
   of the MEX API become those of the C library, and an error ends the process instead of throwing into the MEX gateway. */
#ifndef MODIFY_FOR_MEX_H
#define MODIFY_FOR_MEX_H

#include <stdlib.h>

#include <dynblas.h>
#include <dynlapack.h>

#ifdef __cplusplus
extern "C" {
# define PYDYN_NORETURN [[noreturn]]
#else
# define PYDYN_NORETURN _Noreturn
#endif

/* like mxMalloc, mxCalloc and mxRealloc these never return after a failed allocation */
void* pydyn_malloc(size_t n);
void* pydyn_calloc(size_t n, size_t size);
void* pydyn_realloc(void* p, size_t n);
PYDYN_NORETURN void msExit(int status);

#ifdef __cplusplus
}
#endif

#define dw_malloc pydyn_malloc
#define dw_calloc pydyn_calloc
#define dw_realloc pydyn_realloc
#define dw_free free
#define dw_exit msExit
#define OCTAVE_QUIT ((void)0)

#endif
