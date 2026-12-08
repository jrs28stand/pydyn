/* The part of the MATLAB/Octave MEX header that Dynare 7.2's bytecode MEX file (mex/sources/bytecode) uses, declared as
   in Octave's mex.h (MX_HAS_INTERLEAVED_COMPLEX): build.sh compiles the bytecode sources unchanged against this header,
   and mex_capi.cc implements these functions on arrays that live in memory.  The names Octave's mex.h maps with macros
   (mxCreateDoubleMatrix -> mxCreateDoubleMatrix_interleaved, ...) are mapped here in the same way.  mexPrintf is
   variadic here (the bytecode code formats with printf), under the name pydyn_mexPrintf so that the Fortran MEX files'
   plain-string mexPrintf keeps working. */
#ifndef PYDYN_BYTECODE_MEX_H
#define PYDYN_BYTECODE_MEX_H
#include <cstddef>
#include <cstdint>

struct mxArray_tag;
typedef struct mxArray_tag mxArray;
typedef size_t mwSize;
typedef size_t mwIndex;
typedef enum { mxREAL = 0, mxCOMPLEX = 1 } mxComplexity;

#define mxCreateDoubleMatrix mxCreateDoubleMatrix_interleaved
#define mxCreateDoubleScalar mxCreateDoubleScalar_interleaved
#define mxCreateSparse mxCreateSparse_interleaved
#define mxCreateStructArray mxCreateStructArray_interleaved
#define mexPrintf pydyn_mexPrintf

extern "C"
{
  void* mxMalloc(size_t n);
  void* mxCalloc(size_t n, size_t size);
  void* mxRealloc(void* p, size_t n);
  void mxFree(void* p);
  void mxDestroyArray(mxArray* a);
  mxArray* mxDuplicateArray(const mxArray* a);
  int mexPrintf(const char* fmt, ...);
  [[noreturn]] void mexErrMsgTxt(const char* msg);
  void mexWarnMsgTxt(const char* msg);
  int mexEvalString(const char* cmd);
  int mexCallMATLAB(int nlhs, mxArray** plhs, int nrhs, mxArray** prhs, const char* name);
  double* mxGetDoubles(const mxArray* a);
  size_t mxGetM(const mxArray* a);
  size_t mxGetN(const mxArray* a);
  size_t mxGetNumberOfElements(const mxArray* a);
  double mxGetScalar(const mxArray* a);
  bool mxIsChar(const mxArray* a);
  bool mxIsStruct(const mxArray* a);
  bool mxIsCell(const mxArray* a);
  mxArray* mxCreateDoubleMatrix(mwSize m, mwSize n, mxComplexity c);
  mxArray* mxCreateDoubleScalar(double v);
  mxArray* mxCreateString(const char* s);
  mxArray* mxCreateCellMatrix(mwSize m, mwSize n);
  mxArray* mxCreateSparse(mwSize m, mwSize n, mwSize nzmax, mxComplexity c);
  mxArray* mxCreateStructArray(mwSize ndim, const mwSize* dims, int nfields, const char** fieldnames);
  mxArray* mxGetCell(const mxArray* a, mwIndex i);
  void mxSetCell(mxArray* a, mwIndex i, mxArray* v);
  int mxGetFieldNumber(const mxArray* a, const char* name);
  mxArray* mxGetFieldByNumber(const mxArray* a, mwIndex i, int field);
  void mxSetFieldByNumber(mxArray* a, mwIndex i, int field, mxArray* v);
  int mxAddField(mxArray* a, const char* name);
  int mxGetString(const mxArray* a, char* buf, mwSize buflen);
  char* mxArrayToString(const mxArray* a);
  mwIndex* mxGetIr(const mxArray* a);
  mwIndex* mxGetJc(const mxArray* a);
  size_t mxGetNzmax(const mxArray* a);
  void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]);
}
#endif
