/*
 * This file is part of pydyn.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of
 * the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
 * the GNU General Public License (file LICENSE) for details.
 */
/* A small in-memory implementation of the part of the MATLAB/Octave MEX API that Dynare 7.2's Fortran MEX files use, so
   that those files can be compiled unchanged (only their entry point renamed, see build.sh) into libpydyn_korder.so and
   called from Python: k_order_simul, k_order_mean, folded_to_unfolded_dr, local_state_space_iteration_k and
   local_state_space_iteration_3 (mex/sources/{k_order_simul, k_order_mean, folded_to_unfolded_dr,
   local_state_space_iterations} with mex/sources/libkordersim).

   The symbol names are Octave's (matlab_mex.F08 compiled without MATLAB_MEX_FILE: plain names, and the
   "_interleaved" suffix for the creation functions).  Arrays live in an arena that pydyn_mx_reset() empties; the
   Python side serialises the calls (pydyn.korder holds a lock).  mexErrMsgTxt throws a C++ exception that the entry
   point pydyn_mex_call catches (the Fortran objects are compiled with -fexceptions so that it unwinds through them):
   the error message is then the one Dynare's MEX file gives. */
#include <algorithm>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
enum Cls
{
  DOUBLE = 6,
  LOGICAL = 3,
  STRUCT = 2,
  CHAR = 4,
  CELL = 1
};

struct Arr
{
  int cls {DOUBLE};
  size_t m {0}, n {0};
  size_t dims[2] {0, 0};
  std::vector<double> d;
  std::vector<bool> dummy;
  std::vector<unsigned char> l; // logicals (mxLogical is a C bool: one byte)
  std::vector<std::string> fnames;
  std::vector<Arr*> fvals; // element-major: fvals[element * fnames.size() + field]
  size_t nel {1};          // number of elements of a struct array (1 for the 1x1 structs)
  std::vector<Arr*> cells;
  std::string s;
};

std::vector<std::unique_ptr<Arr>> arena;
std::mutex arena_mutex;
std::string printed;

Arr*
make(int cls, size_t m, size_t n)
{
  auto a = std::make_unique<Arr>();
  a->cls = cls;
  a->m = m;
  a->n = n;
  a->dims[0] = m;
  a->dims[1] = n;
  if (cls == DOUBLE)
    a->d.assign(m * n, 0.);
  else if (cls == LOGICAL)
    a->l.assign(m * n, 0);
  else if (cls == CELL)
    a->cells.assign(m * n, nullptr);
  Arr* p = a.get();
  std::lock_guard<std::mutex> lk {arena_mutex};
  arena.push_back(std::move(a));
  return p;
}

struct MexError : std::runtime_error
{
  using std::runtime_error::runtime_error;
};

[[noreturn]] void
unsupported(const char* f)
{
  throw MexError(std::string {"pydyn: MEX function "} + f + " is not available outside MATLAB/Octave");
}

inline Arr*
A(const void* p)
{
  return static_cast<Arr*>(const_cast<void*>(p));
}

size_t
numel(const Arr* a)
{
  return a->cls == STRUCT ? a->nel : a->m * a->n;
}
} // namespace

extern "C"
{
  /* ---- the MEX API (names as matlab_mex.F08 binds them under Octave) ---- */
  bool mxIsNumeric(const void* p) { return A(p)->cls == DOUBLE; }
  bool mxIsComplex(const void*) { return false; }
  size_t mxGetNumberOfDimensions(const void*) { return 2; }
  size_t mxGetNumberOfElements(const void* p) { return numel(A(p)); }
  const size_t* mxGetDimensions(const void* p) { return A(p)->dims; }
  size_t mxGetM(const void* p) { return A(p)->m; }
  size_t mxGetN(const void* p) { return A(p)->n; }
  bool mxIsEmpty(const void* p) { return numel(A(p)) == 0; }
  void* mxCreateDoubleMatrix_interleaved(size_t m, size_t n, int) { return make(DOUBLE, m, n); }
  void*
  mxCreateDoubleScalar_interleaved(double v)
  {
    Arr* a = make(DOUBLE, 1, 1);
    a->d[0] = v;
    return a;
  }
  void*
  mxCreateNumericMatrix_interleaved(size_t m, size_t n, int cls, int)
  {
    if (cls != DOUBLE)
      unsupported("mxCreateNumericMatrix (non-double class)");
    return make(DOUBLE, m, n);
  }
  void*
  mxCreateNumericArray_interleaved(size_t ndim, const size_t* dims, int cls, int)
  {
    if (cls != DOUBLE || ndim > 2)
      unsupported("mxCreateNumericArray (non-double class or N-d)");
    return make(DOUBLE, ndim > 0 ? dims[0] : 0, ndim > 1 ? dims[1] : 1);
  }
  bool mxIsScalar(const void* p) { return numel(A(p)) == 1; }
  double
  mxGetScalar(const void* p)
  {
    Arr* a = A(p);
    if (a->cls == DOUBLE)
      return a->d.empty() ? 0. : a->d[0];
    if (a->cls == LOGICAL)
      return a->l.empty() ? 0. : static_cast<double>(a->l[0]);
    return 0.;
  }
  bool mxIsDouble(const void* p) { return A(p)->cls == DOUBLE; }
  double* mxGetDoubles(const void* p) { return A(p)->cls == DOUBLE ? A(p)->d.data() : nullptr; }
  bool mxIsInt32(const void*) { return false; }
  void* mxGetInt32s(const void*) { return nullptr; }
  bool mxIsInt64(const void*) { return false; }
  void* mxGetInt64s(const void*) { return nullptr; }
  void* mxGetComplexDoubles(const void*) { return nullptr; }
  void* mxCreateSparse_interleaved(size_t, size_t, size_t, int) { unsupported("mxCreateSparse"); }
  bool mxIsSparse(const void*) { return false; }
  size_t mxGetNzmax(const void*) { return 0; }
  void* mxGetIr(const void*) { unsupported("mxGetIr"); }
  void* mxGetJc(const void*) { unsupported("mxGetJc"); }
  void*
  mxGetData(const void* p)
  {
    Arr* a = A(p);
    return a->cls == DOUBLE ? static_cast<void*>(a->d.data()) : static_cast<void*>(a->l.data());
  }
  void*
  mxCreateString(const char* s)
  {
    Arr* a = make(CHAR, 1, std::strlen(s));
    a->s = s;
    return a;
  }
  bool mxIsChar(const void* p) { return A(p)->cls == CHAR; }
  bool mxIsLogical(const void* p) { return A(p)->cls == LOGICAL; }
  bool mxIsLogicalScalar(const void* p) { return A(p)->cls == LOGICAL && numel(A(p)) == 1; }
  bool mxIsLogicalScalarTrue(const void* p) { return mxIsLogicalScalar(p) && A(p)->l[0]; }
  void*
  mxCreateLogicalScalar_interleaved(bool v)
  {
    Arr* a = make(LOGICAL, 1, 1);
    a->l[0] = v;
    return a;
  }
  void* mxGetLogicals(const void* p) { return A(p)->l.data(); }
  bool
  mxIsClass(const void* p, const char* name)
  {
    static const std::map<std::string, int> names {
        {"double", DOUBLE}, {"logical", LOGICAL}, {"struct", STRUCT}, {"char", CHAR}, {"cell", CELL}};
    auto it = names.find(name);
    return it != names.end() && it->second == A(p)->cls;
  }
  void*
  mxCreateStructMatrix_interleaved(size_t m, size_t n, int nfields, const char** fieldnames)
  {
    if (m * n != 1)
      unsupported("mxCreateStructMatrix (struct arrays)");
    Arr* a = make(STRUCT, 1, 1);
    for (int i {0}; i < nfields; i++)
      {
        a->fnames.emplace_back(fieldnames[i]);
        a->fvals.push_back(nullptr);
      }
    return a;
  }
  bool mxIsStruct(const void* p) { return A(p)->cls == STRUCT; }
  void*
  mxGetField(const void* p, size_t index, const char* fieldname)
  {
    Arr* a = A(p);
    if (a->cls != STRUCT || index != 0)
      return nullptr;
    for (size_t i {0}; i < a->fnames.size(); i++)
      if (a->fnames[i] == fieldname)
        return a->fvals[i];
    return nullptr;
  }
  void
  mxSetField(void* p, size_t index, const char* fieldname, void* value)
  {
    Arr* a = A(p);
    if (a->cls != STRUCT || index != 0)
      unsupported("mxSetField (not a 1x1 struct)");
    for (size_t i {0}; i < a->fnames.size(); i++)
      if (a->fnames[i] == fieldname)
        {
          a->fvals[i] = A(value);
          return;
        }
    unsupported("mxSetField (unknown field)");
  }
  int mxGetNumberOfFields(const void* p) { return static_cast<int>(A(p)->fnames.size()); }
  void*
  mxCreateStructArray_interleaved(size_t ndim, const size_t* dims, int nfields, const char** fieldnames)
  {
    size_t n {1};
    for (size_t i {0}; i < ndim; i++)
      n *= dims[i];
    Arr* a = make(STRUCT, ndim > 0 ? dims[0] : 1, n / (ndim > 0 && dims[0] > 0 ? dims[0] : 1));
    a->nel = n;
    for (int i {0}; i < nfields; i++)
      a->fnames.emplace_back(fieldnames[i]);
    a->fvals.assign(n * a->fnames.size(), nullptr);
    return a;
  }
  int
  mxGetFieldNumber(const void* p, const char* name)
  {
    Arr* a = A(p);
    if (a->cls != STRUCT)
      return -1;
    for (size_t i {0}; i < a->fnames.size(); i++)
      if (a->fnames[i] == name)
        return static_cast<int>(i);
    return -1;
  }
  void*
  mxGetFieldByNumber(const void* p, size_t index, int field)
  {
    Arr* a = A(p);
    if (a->cls != STRUCT || field < 0 || static_cast<size_t>(field) >= a->fnames.size() || index >= a->nel)
      return nullptr;
    return a->fvals[index * a->fnames.size() + field];
  }
  void
  mxSetFieldByNumber(void* p, size_t index, int field, void* value)
  {
    Arr* a = A(p);
    if (a->cls != STRUCT || field < 0 || static_cast<size_t>(field) >= a->fnames.size() || index >= a->nel)
      unsupported("mxSetFieldByNumber (bad index)");
    a->fvals[index * a->fnames.size() + field] = A(value);
  }
  int
  mxAddField(void* p, const char* name)
  {
    Arr* a = A(p);
    if (a->cls != STRUCT)
      return -1;
    int f = mxGetFieldNumber(p, name);
    if (f >= 0)
      return f;
    size_t nf = a->fnames.size();
    std::vector<Arr*> nv((nf + 1) * a->nel, nullptr);
    for (size_t e {0}; e < a->nel; e++)
      for (size_t i {0}; i < nf; i++)
        nv[e * (nf + 1) + i] = a->fvals[e * nf + i];
    a->fvals = std::move(nv);
    a->fnames.emplace_back(name);
    return static_cast<int>(nf);
  }
  void* mxMalloc(size_t n) { return std::malloc(n ? n : 1); }
  void* mxCalloc(size_t n, size_t size) { return std::calloc(n ? n : 1, size ? size : 1); }
  void* mxRealloc(void* p, size_t n) { return std::realloc(p, n ? n : 1); }
  int
  mxGetString(const void* p, char* buf, size_t buflen)
  {
    const std::string& s = A(p)->s;
    if (buflen == 0)
      return 1;
    size_t k = std::min(s.size(), buflen - 1);
    std::memcpy(buf, s.data(), k);
    buf[k] = 0;
    return k < s.size() ? 1 : 0;
  }
  void mexWarnMsgTxt(const char* msg) { printed += std::string {"Warning: "} + msg + "\n"; }
  int mexEvalString(const char*) { return 0; }
  int
  pydyn_mexPrintf(const char* fmt, ...)
  {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = std::vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    if (n > 0)
      {
        std::string buf(static_cast<size_t>(n) + 1, '\0');
        std::vsnprintf(buf.data(), buf.size(), fmt, ap2);
        buf.resize(static_cast<size_t>(n));
        printed += buf;
      }
    va_end(ap2);
    return n;
  }
  void* mxCreateCellMatrix(size_t m, size_t n) { return make(CELL, m, n); }
  bool mxIsCell(const void* p) { return A(p)->cls == CELL; }
  void* mxGetCell(const void* p, size_t i) { return A(p)->cells.at(i); }
  void mxSetCell(void* p, size_t i, void* v) { A(p)->cells.at(i) = A(v); }
  void mxDestroyArray(void*) {} // arrays live until pydyn_mx_reset()
  void*
  mxDuplicateArray(const void* p)
  {
    const Arr* a = A(p);
    Arr* b = make(a->cls, a->m, a->n);
    // the payload is copied; the arrays that cells and struct fields point to are shared (nothing modifies them)
    b->dims[0] = a->dims[0];
    b->dims[1] = a->dims[1];
    b->d = a->d;
    b->l = a->l;
    b->fnames = a->fnames;
    b->fvals = a->fvals;
    b->nel = a->nel;
    b->cells = a->cells;
    b->s = a->s;
    return b;
  }
  void*
  mxArrayToString(const void* p)
  {
    const std::string& s = A(p)->s;
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
  }
  void mxFree(void* p) { std::free(p); }
  void dgesvd_(const char*, const char*, const int*, const int*, double*, const int*, double*, double*, const int*, double*,
               const int*, double*, const int*, int*);
  /* The one MATLAB function bytecode's own code asks for that does not need MATLAB's iterative solvers: svd of a square
     matrix with three outputs ([U, S, V] = svd(A), in Singular_display).  Any other function (ilu, gmres, bicgstab, the
     user's external functions) is refused: mexErrMsgTxt's exception reaches pydyn_mex_call. */
  int
  mexCallMATLAB(int nlhs, void** plhs, int nrhs, void** prhs, const char* name)
  {
    if (std::string {name} == "svd" && nrhs == 1 && nlhs == 3 && A(prhs[0])->cls == DOUBLE)
      {
        Arr* in = A(prhs[0]);
        int m = static_cast<int>(in->m), n = static_cast<int>(in->n), k = std::min(m, n);
        std::vector<double> a = in->d;
        Arr* U = make(DOUBLE, m, m);
        Arr* S = make(DOUBLE, m, n);
        Arr* V = make(DOUBLE, n, n);
        std::vector<double> s(k), vt(static_cast<size_t>(n) * n);
        int lwork = -1, info = 0;
        double wq;
        dgesvd_("A", "A", &m, &n, a.data(), &m, s.data(), U->d.data(), &m, vt.data(), &n, &wq, &lwork, &info);
        std::vector<double> work(static_cast<size_t>(wq) + 1);
        lwork = static_cast<int>(work.size());
        dgesvd_("A", "A", &m, &n, a.data(), &m, s.data(), U->d.data(), &m, vt.data(), &n, work.data(), &lwork, &info);
        if (info != 0)
          return 1;
        for (int i = 0; i < k; i++)
          S->d[static_cast<size_t>(i) * m + i] = s[i];
        for (int i = 0; i < n; i++)
          for (int j = 0; j < n; j++)
            V->d[static_cast<size_t>(j) * n + i] = vt[static_cast<size_t>(i) * n + j];
        plhs[0] = U;
        plhs[1] = S;
        plhs[2] = V;
        return 0;
      }
    throw MexError(std::string {"pydyn: MATLAB function "} + name + " (called by Dynare's MEX code) is not available outside MATLAB/Octave");
  }
  void* mexCallMATLABWithTrap(int, void**, int, void**, const char*) { unsupported("mexCallMATLABWithTrap"); }
  [[noreturn]] void mexErrMsgTxt(const char* msg) { throw MexError(msg); }
  [[noreturn]] void mexErrMsgIdAndTxt(const char*, const char* msg) { throw MexError(msg); }
  void mexPrintf(const char* msg) { printed += msg; }

  /* ---- the Fortran MEX entry points, renamed by build.sh ---- */
  /* the bytecode MEX file (Dynare's mex/sources/bytecode), when build.sh could build it (SuiteSparse's UMFPACK) */
  void pydyn_mex_bytecode(int, void**, int, const void**) __attribute__((weak));
  void pydyn_mex_k_order_simul(int, void**, int, const void**);
  void pydyn_mex_k_order_mean(int, void**, int, const void**);
  void pydyn_mex_folded_to_unfolded_dr(int, void**, int, const void**);
  void pydyn_mex_local_state_space_iteration_k(int, void**, int, const void**);
  void pydyn_mex_local_state_space_iteration_3(int, void**, int, const void**);

  /* ---- the interface for Python ---- */
  void
  pydyn_mx_reset()
  {
    std::lock_guard<std::mutex> lk {arena_mutex};
    arena.clear();
    printed.clear();
  }
  void*
  pydyn_mx_double(int m, int n, const double* data)
  {
    Arr* a = make(DOUBLE, m, n);
    if (data)
      std::memcpy(a->d.data(), data, sizeof(double) * static_cast<size_t>(m) * n);
    return a;
  }
  void*
  pydyn_mx_logical(int v)
  {
    return mxCreateLogicalScalar_interleaved(v != 0);
  }
  void* pydyn_mx_string(const char* s) { return mxCreateString(s); }
  void* pydyn_mx_cell(int m, int n) { return make(CELL, m, n); }
  void pydyn_mx_cell_set(void* c, int i, void* v) { A(c)->cells.at(i) = A(v); }
  void*
  pydyn_mx_struct()
  {
    return make(STRUCT, 1, 1);
  }
  void
  pydyn_mx_struct_set(void* s, const char* name, void* v)
  {
    Arr* a = A(s);
    for (size_t i {0}; i < a->fnames.size(); i++)
      if (a->fnames[i] == name)
        {
          a->fvals[i] = A(v);
          return;
        }
    a->fnames.emplace_back(name);
    a->fvals.push_back(A(v));
  }
  /* class (6 double, 3 logical, 2 struct), rows, columns */
  int
  pydyn_mx_info(const void* p, size_t* m, size_t* n)
  {
    *m = A(p)->m;
    *n = A(p)->n;
    return A(p)->cls;
  }
  const double* pydyn_mx_data(const void* p) { return A(p)->d.data(); }
  int pydyn_mx_nfields(const void* p) { return static_cast<int>(A(p)->fnames.size()); }
  const char* pydyn_mx_fieldname(const void* p, int i) { return A(p)->fnames.at(i).c_str(); }
  void* pydyn_mx_fieldvalue(const void* p, int i) { return A(p)->fvals.at(i); }
  /* struct arrays (bytecode's evaluate output: one element per block) */
  size_t pydyn_mx_nel(const void* p) { return numel(A(p)); }
  void*
  pydyn_mx_fieldvalue_at(const void* p, size_t element, int field)
  {
    const Arr* a = A(p);
    return a->fvals.at(element * a->fnames.size() + field);
  }
  const char* pydyn_mx_printed() { return printed.c_str(); }

  /* Calls the MEX file ``name`` with nrhs inputs; plhs receives nlhs outputs.  Returns 0, or 1 with Dynare's error
     message in err (errlen bytes). */
  int
  pydyn_mex_call(const char* name, int nlhs, void** plhs, int nrhs, const void** prhs, char* err, int errlen)
  {
    using Fn = void (*)(int, void**, int, const void**);
    static const std::map<std::string, Fn> table {
        {"k_order_simul", pydyn_mex_k_order_simul},
        {"k_order_mean", pydyn_mex_k_order_mean},
        {"folded_to_unfolded_dr", pydyn_mex_folded_to_unfolded_dr},
        {"local_state_space_iteration_k", pydyn_mex_local_state_space_iteration_k},
        {"local_state_space_iteration_3", pydyn_mex_local_state_space_iteration_3},
        {"bytecode", pydyn_mex_bytecode}};
    auto it = table.find(name);
    if (it == table.end() || !it->second)
      {
        std::snprintf(err, errlen, "unknown MEX file %s (the bytecode MEX file is built by korder/build.sh when SuiteSparse is installed)", name);
        return 1;
      }
    for (int i {0}; i < nlhs; i++)
      plhs[i] = nullptr;
    try
      {
        it->second(nlhs, plhs, nrhs, prhs);
        return 0;
      }
    catch (const std::exception& e)
      {
        std::snprintf(err, errlen, "%s", e.what());
      }
    catch (...)
      {
        std::snprintf(err, errlen, "unknown exception in %s", name);
      }
    return 1;
  }
}
