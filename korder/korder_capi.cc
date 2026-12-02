/*
 * This file is part of pydyn.
 *
 * It is adapted from mex/sources/k_order_perturbation/k_order_perturbation.cc in Dynare 7.2
 * (Copyright (C) 2008-2026 Dynare Team, https://www.dynare.org), modified in 2026, and is meant
 * to be compiled together with Dynare's libkorder sources.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of
 * the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
 * the GNU General Public License (file LICENSE) for details.
 */
/* C interface to Dynare's k-order perturbation library (libkorder), for use from Python.
   Replaces the MEX gateway mex/sources/k_order_perturbation/k_order_perturbation.cc:
   model derivatives are passed in precomputed instead of being obtained by calling MATLAB. */
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "dynblas.h"
#include "GeneralSylvester.hh"
#include "approximation.hh"
#include "dynamic_abstract_class.hh"
#include "dynare_exception.hh"
#include "exception.hh"
#include "k_ord_dynare.hh"
#include "kord_exception.hh"
#include "SylvException.hh"
#include "approximation_welfare.hh"
#include "k_ord_objective.hh"
#include "thread_pool.hh"
#include "tl_exception.hh"

extern "C"
{
  // LAPACK routines that dynlapack.h does not declare (the system's reference LAPACK, as Octave's)
  void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda,
               double* b, const int* ldb, int* info);
  void dpocon_(const char* uplo, const int* n, const double* a, const int* lda, const double* anorm,
               double* rcond, double* work, int* iwork, int* info);
  void dtrcon_(const char* norm, const char* uplo, const char* diag, const int* n, const double* a,
               const int* lda, double* rcond, double* work, int* iwork, int* info);
  void dtrtrs_(const char* uplo, const char* trans, const char* diag, const int* n, const int* nrhs,
               const double* a, const int* lda, double* b, const int* ldb, int* info);
  void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
  void dgetrf_(const int* m, const int* n, double* a, const int* lda, int* ipiv, int* info);
  void dgetrs_(const char* trans, const int* n, const int* nrhs, const double* a, const int* lda,
               const int* ipiv, double* b, const int* ldb, int* info);
  void dgecon_(const char* norm, const int* n, const double* a, const int* lda, const double* anorm,
               double* rcond, double* work, int* iwork, int* info);
}

/* Dynare's mex/sources/kronecker/sparse_hessian_times_B_kronecker_C.cc is compiled into the library by build.sh
   (the two kernels below are its own code, not a copy); its mexFunction is never called. */
void sparse_hessian_times_B_kronecker_B(const mwIndex* isparseA, const mwIndex* jsparseA,
                                        const double* vsparseA, const double* B, double* D,
                                        size_t mA, size_t nA, size_t mB, size_t nB,
                                        int number_of_threads);
void sparse_hessian_times_B_kronecker_C(const mwIndex* isparseA, const mwIndex* jsparseA,
                                        const double* vsparseA, const double* B, const double* C,
                                        double* D, size_t mA, size_t nA, size_t mB, size_t nB,
                                        size_t mC, size_t nC, int number_of_threads);

namespace
{
struct SparseDeriv
{
  int nnz;
  std::vector<int> rows;  // nnz, 0-based equation index
  std::vector<int> cols;  // nnz*order, row-major, 0-based Dynare column index
  std::vector<double> vals;
};

class DynamicModelPrecomputed : public DynamicModelAC
{
  std::vector<SparseDeriv> derivs;  // derivs[o-1] is the order-o derivative

public:
  DynamicModelPrecomputed(int order_arg, std::vector<SparseDeriv> derivs_arg) :
      DynamicModelAC {order_arg, nullptr, nullptr, nullptr, {}}, derivs {std::move(derivs_arg)}
  {
  }
  void
  eval([[maybe_unused]] const Vector& y, [[maybe_unused]] const Vector& x,
       [[maybe_unused]] const Vector& params, [[maybe_unused]] const Vector& ySteady,
       Vector& residual, const std::map<int, int>& dynToDynpp,
       TensorContainer<FSSparseTensor>& derivatives) noexcept(false) override
  {
    residual.zeros();
    for (int o {1}; o <= order; o++)
      {
        const SparseDeriv& d {derivs[o - 1]};
        IntSequence s(o, 0);
        auto tensor = std::make_unique<FSSparseTensor>(o, dynToDynpp.size(), residual.length());
        for (int k {0}; k < d.nnz; k++)
          {
            for (int i {0}; i < o; i++)
              s[i] = dynToDynpp.at(d.cols[k * o + i]);
            s.sort();
            tensor->insert(s, d.rows[k], d.vals[k]);
          }
        derivatives.insert(std::move(tensor));
      }
  }
};

struct Result
{
  std::map<std::string, std::vector<double>> data;
  std::map<std::string, std::pair<int, int>> dims;
  std::string error;
};

void
store(Result& r, const std::string& name, int nrows, int ncols, const double* base)
{
  r.dims[name] = {nrows, ncols};
  r.data[name].assign(base, base + static_cast<size_t>(nrows) * ncols);
}

void
store_deriv(Result& r, const Symmetry& sym, const FGSContainer& derivs, const std::string& name)
{
  auto x = derivs.get(sym).unfold();
  store(r, name, x->nrows(), x->ncols(), x->getData().base());
}
}

extern "C" void pydyn_objective_set(double resid, int order, const int* nnz, const int* cols,
                                    const double* vals, int sort_keys);

extern "C"
{
  /* Returns an opaque handle (never null). Check pydyn_korder_error() before reading results.
     cols[] for order o holds nnz[o-1]*o entries; rows/cols/vals are concatenated over orders. */
  void* pydyn_korder_welfare(int order, int nstat, int npred, int nboth, int nfwrd, int nexo, int npar,
                             const double* ys, const double* sigma_e, const double* params,
                             const int* dr_order, const int* nnz, const int* rows, const int* cols,
                             const double* vals, double qz_criterium, int pruning, int num_threads,
                             double discount_factor, double obj_resid, const int* obj_nnz,
                             const int* obj_cols, const double* obj_vals, int sort_keys);

  void*
  pydyn_korder_solve(int order, int nstat, int npred, int nboth, int nfwrd, int nexo, int npar,
                     const double* ys, const double* sigma_e, const double* params,
                     const int* dr_order, const int* nnz, const int* rows, const int* cols,
                     const double* vals, double qz_criterium, int pruning, int num_threads)
  {
    return pydyn_korder_welfare(order, nstat, npred, nboth, nfwrd, nexo, npar, ys, sigma_e, params,
                                dr_order, nnz, rows, cols, vals, qz_criterium, pruning, num_threads,
                                0., 0., nullptr, nullptr, nullptr, 1);
  }

  /* pydyn_korder_solve, then (if obj_nnz is not null) k_order_welfare.cc: the derivatives of the conditional welfare
     W_0 ... W_order (folded, as the MEX file's output), from the planner objective's residual and derivatives
     (obj_nnz[o-1] entries of order o; obj_cols holds o declaration-order indices per entry, concatenated). */
  void*
  pydyn_korder_welfare(int order, int nstat, int npred, int nboth, int nfwrd, int nexo, int npar,
                       const double* ys, const double* sigma_e, const double* params,
                       const int* dr_order, const int* nnz, const int* rows, const int* cols,
                       const double* vals, double qz_criterium, int pruning, int num_threads,
                       double discount_factor, double obj_resid, const int* obj_nnz,
                       const int* obj_cols, const double* obj_vals, int sort_keys)
  {
    auto res = new Result;
    try
      {
        const int nendo {nstat + npred + nboth + nfwrd};
        std::vector<SparseDeriv> derivs;
        for (int o {1}; o <= order; o++)
          {
            SparseDeriv d;
            d.nnz = nnz[o - 1];
            d.rows.assign(rows, rows + d.nnz);
            d.cols.assign(cols, cols + static_cast<size_t>(d.nnz) * o);
            d.vals.assign(vals, vals + d.nnz);
            rows += d.nnz;
            cols += static_cast<size_t>(d.nnz) * o;
            vals += d.nnz;
            derivs.push_back(std::move(d));
          }
        Vector ySteady(nendo), modParams(std::max(npar, 1));
        std::copy_n(ys, nendo, ySteady.base());
        modParams.zeros();
        std::copy_n(params, npar, modParams.base());
        TwoDMatrix vCov(nexo, nexo);
        std::copy_n(sigma_e, nexo * nexo, vCov.getData().base());
        std::vector<int> drOrder(dr_order, dr_order + nendo);
        std::vector<std::string> endoNames, exoNames;
        for (int i {0}; i < nendo; i++)
          endoNames.push_back("y" + std::to_string(i));
        for (int i {0}; i < nexo; i++)
          exoNames.push_back("u" + std::to_string(i));

        Journal journal;
        TLStatic::init(order, nstat + 2 * npred + 3 * nboth + 2 * nfwrd + nexo);
        thread_pool::initialize(std::max(num_threads, 1));
        const int nSteps {0};
        KordpDynare dynare(endoNames, exoNames, nexo, npar, ySteady, vCov, modParams, nstat, npred,
                           nfwrd, nboth, nSteps, order, journal,
                           std::make_unique<DynamicModelPrecomputed>(order, std::move(derivs)),
                           drOrder);
        Approximation app(dynare, journal, nSteps, false, pruning != 0, qz_criterium);
        app.walkStochSteady();

        const FoldDecisionRule& fdr = app.getFoldDecisionRule();
        for (int i {0}; i <= order; i++)
          {
            const FFSTensor& t = fdr.get(Symmetry {i});
            store(*res, "g_" + std::to_string(i), t.nrows(), t.ncols(), t.getData().base());
          }
        if (pruning)
          {
            const UnfoldDecisionRule& udr = app.getUnfoldDecisionRulePruning();
            for (int i {0}; i <= order; i++)
              {
                const UFSTensor& t = udr.get(Symmetry {i});
                store(*res, "pruning_g_" + std::to_string(i), t.nrows(), t.ncols(),
                      t.getData().base());
              }
          }
        const FGSContainer& d = app.get_rule_ders();
        store_deriv(*res, Symmetry {1, 0, 0, 0}, d, "gy");
        store_deriv(*res, Symmetry {0, 1, 0, 0}, d, "gu");
        if (order >= 2)
          {
            store_deriv(*res, Symmetry {2, 0, 0, 0}, d, "gyy");
            store_deriv(*res, Symmetry {0, 2, 0, 0}, d, "guu");
            store_deriv(*res, Symmetry {1, 1, 0, 0}, d, "gyu");
            store_deriv(*res, Symmetry {0, 0, 0, 2}, d, "gss");
          }
        if (order >= 3)
          {
            store_deriv(*res, Symmetry {3, 0, 0, 0}, d, "gyyy");
            store_deriv(*res, Symmetry {0, 3, 0, 0}, d, "guuu");
            store_deriv(*res, Symmetry {2, 1, 0, 0}, d, "gyyu");
            store_deriv(*res, Symmetry {1, 2, 0, 0}, d, "gyuu");
            store_deriv(*res, Symmetry {1, 0, 0, 2}, d, "gyss");
            store_deriv(*res, Symmetry {0, 1, 0, 2}, d, "guss");
          }
        if (obj_nnz)
          {
            // k_order_welfare.cc after walkStochSteady()
            pydyn_objective_set(obj_resid, order, obj_nnz, obj_cols, obj_vals, sort_keys);
            auto objectiveFile = std::make_unique<ObjectiveMFile>(
                "pydyn", order, nullptr, nullptr, nullptr, std::vector<const mxArray*> {});
            KordwDynare welfare(dynare, journal, modParams, std::move(objectiveFile), drOrder);
            ApproximationWelfare appwel(welfare, discount_factor, app.get_rule_ders(),
                                        app.get_rule_ders_s(), journal);
            appwel.approxAtSteady();
            const FoldDecisionRule& cond_fdr = appwel.getFoldCondWel();
            for (int i {0}; i <= order; i++)
              {
                const FFSTensor& t = cond_fdr.get(Symmetry {i});
                store(*res, "W_" + std::to_string(i), t.nrows(), t.ncols(), t.getData().base());
              }
          }
      }
    catch (const KordException& e)
      {
        res->error = "Kord exception: " + e.get_message();
      }
    catch (const TLException& e)
      {
        res->error = "tensor library exception";
      }
    catch (SylvException& e)
      {
        res->error = "Sylvester solver exception";
      }
    catch (const DynareException& e)
      {
        res->error = "KordDynare exception: " + e.message();
      }
    catch (const ogu::Exception& e)
      {
        res->error = "general exception: " + e.message();
      }
    catch (const std::exception& e)
      {
        res->error = std::string {"C++ exception: "} + e.what();
      }
    catch (...)
      {
        res->error = "unknown C++ exception";
      }
    if (res->error.empty() && res->data.empty())
      res->error = "no output";
    return res;
  }

  const char*
  pydyn_korder_error(void* h)
  {
    return static_cast<Result*>(h)->error.c_str();
  }

  int
  pydyn_korder_dims(void* h, const char* name, int* nrows, int* ncols)
  {
    auto r = static_cast<Result*>(h);
    auto it = r->dims.find(name);
    if (it == r->dims.end())
      return 0;
    *nrows = it->second.first;
    *ncols = it->second.second;
    return 1;
  }

  void
  pydyn_korder_copy(void* h, const char* name, double* out)
  {
    auto r = static_cast<Result*>(h);
    const auto& v = r->data.at(name);
    std::copy(v.begin(), v.end(), out);
  }

  void
  pydyn_korder_free(void* h)
  {
    delete static_cast<Result*>(h);
  }

  /* ---- second-order solver of Dynare's MATLAB path (dyn_second_order_solver.m): the three MEX kernels ---- */

  /* gensylv.mex, one output: solves A X + B X (C (x) ... (x) C) = D (GeneralSylvester, mex/sources/gensylv/gensylv.cc).
     A is n x n, B n x (n - zero_cols), C is m x m, D and X n x m^order, all column-major. X receives the solution.
     Returns 0, or 1 with a message in err (errlen bytes). */
  int
  pydyn_gensylv(int order, int n, int m, int zero_cols, const double* A, const double* B,
                const double* C, const double* D, double* X, char* err, int errlen)
  {
    try
      {
        int ncols {1};
        for (int i {0}; i < order; i++)
          ncols *= m;
        const int nb {n - zero_cols};
        ConstVector Avec {A, n * n}, Bvec {B, n * nb}, Cvec {C, m * m}, Dvec {D, n * ncols};
        Vector Xvec {X, n * ncols};
        Xvec = Dvec;                                  // gensylv.cc: copy D to X, solve in place
        GeneralSylvester s(order, n, m, zero_cols, Avec, Bvec, Cvec, Xvec, false);
        s.solve();
        return 0;
      }
    catch (const SylvException& e)
      {
        std::snprintf(err, errlen, "%s", e.getMessage().c_str());
      }
    catch (const std::exception& e)
      {
        std::snprintf(err, errlen, "%s", e.what());
      }
    catch (...)
      {
        std::snprintf(err, errlen, "unknown C++ exception");
      }
    return 1;
  }

  /* A_times_B_kronecker_C.mex (Fortran, mex/sources/kronecker/A_times_B_kronecker_C.f08), the same loops and the same
     DGEMM calls: D = A (B (x) C), or A (B (x) B) if C is null. D (mA x nB*nC) must be zero on entry. */
  void
  pydyn_A_times_B_kronecker_C(const double* A, int mA, int nA, const double* B, int mB, int nB,
                              const double* C, int mC, int nC, double* D)
  {
    (void) nA;
    if (!C)
      {
        C = B;
        mC = mB;
        nC = nB;
      }
    const double one {1.};
    int kd {0};
    for (int j {0}; j < nB; j++)
      {
        int ka {0};
        for (int i {0}; i < mB; i++)
          {
            // D(:,kd:kd+nC-1) += B(i,j)·A(:,ka:ka+mC-1)·C
            const double alpha {B[i + static_cast<size_t>(j) * mB]};
            dgemm("N", "N", &mA, &nC, &mC, &alpha, A + static_cast<size_t>(ka) * mA, &mA, C, &mC,
                  &one, D + static_cast<size_t>(kd) * mA, &mA);
            ka += mC;
          }
        kd += nC;
      }
  }

  /* sparse_hessian_times_B_kronecker_C.mex: D = A (B (x) C) (A the sparse Hessian in CSC form, ir/jc as mxGetIr/mxGetJc),
     or A (B (x) B) if C is null; D (mA x nB*nC, or nB*nB) must be zero on entry. */
  void
  pydyn_sparse_hessian_times_B_kronecker_C(const unsigned long* ir, const unsigned long* jc,
                                           const double* v, int mA, int nA, const double* B, int mB,
                                           int nB, const double* C, int mC, int nC, double* D,
                                           int threads)
  {
    static_assert(sizeof(mwIndex) == sizeof(unsigned long));
    if (C)
      sparse_hessian_times_B_kronecker_C(reinterpret_cast<const mwIndex*>(ir),
                                         reinterpret_cast<const mwIndex*>(jc), v, B, C, D, mA, nA,
                                         mB, nB, mC, nC, threads);
    else
      sparse_hessian_times_B_kronecker_B(reinterpret_cast<const mwIndex*>(ir),
                                         reinterpret_cast<const mwIndex*>(jc), v, B, D, mA, nA, mB,
                                         nB, threads);
  }

  /* ---- Octave 8.4's own dense linear algebra, as dyn_second_order_solver.m runs it (same BLAS/LAPACK calls) ---- */

  /* C = A*B for full matrices: liboctave's xgemm (dMatrix.cc): DDOT, DGEMV or DGEMM according to the shapes. */
  void
  pydyn_oct_mtimes(const double* A, int ar, int ac, const double* B, int br, int bc, double* C)
  {
    (void) br;
    if (ar == 0 || ac == 0 || bc == 0)
      {
        std::fill_n(C, static_cast<size_t>(ar) * bc, 0.);
        return;
      }
    const double zero {0.}, one {1.};
    const int inc {1};
    if (bc == 1)
      {
        if (ar == 1)
          C[0] = ddot(&ac, A, &inc, B, &inc);
        else
          dgemv("N", &ar, &ac, &one, A, &ar, B, &inc, &zero, C, &inc);
      }
    else if (ar == 1)
      dgemv("T", &br, &bc, &one, B, &br, A, &inc, &zero, C, &inc);
    else
      dgemm("N", "N", &ar, &bc, &ac, &one, A, &ar, B, &br, &zero, C, &ar);
  }

  /* R = S*D for a sparse S (given here as a full nr x nc array of which the zeros are skipped) and a full D (nc x dc):
     liboctave's SPARSE_FULL_MUL (Sparse-op-defs.h), the same additions in the same order. */
  void
  pydyn_oct_sparse_mtimes(const double* S, int nr, int nc, const double* D, int dc, double* R)
  {
    std::fill_n(R, static_cast<size_t>(nr) * dc, 0.);
    for (int i {0}; i < dc; i++)
      for (int j {0}; j < nc; j++)
        {
          const double tmpval {D[j + static_cast<size_t>(i) * nc]};
          for (int k {0}; k < nr; k++)
            {
              const double sv {S[k + static_cast<size_t>(j) * nr]};
              if (sv != 0.)
                R[k + static_cast<size_t>(i) * nr] += tmpval * sv;
            }
        }
  }

  /* X = A\B for a full square A as Octave's operator does (Matrix::solve, dMatrix.cc): the matrix type probe
     (MatrixType.cc), then dtrtrs for triangular, dpotrf/dpotrs for symmetric positive definite and dgetrf/dgetrs for
     the rest, each after its condition estimate.  Returns 0, or 1 if Octave would warn that the matrix is singular and
     fall back on its least-squares solver (X is then not set); rcond receives the estimate (0 if unknown). */
  int
  pydyn_oct_solve(int n, const double* A, int nrhs, const double* B, double* X, double* rcond_out)
  {
    const size_t nn {static_cast<size_t>(n) * n};
    *rcond_out = 0.;
    // matrix_real_probe
    bool upper {true}, lower {true}, hermitian {true};
    std::vector<double> diag(n);
    for (int j {0}; j < n; j++)
      {
        const double d {A[j + static_cast<size_t>(j) * n]};
        upper = upper && (d != 0.);
        lower = lower && (d != 0.);
        hermitian = hermitian && (d > 0.);
        diag[j] = d;
      }
    for (int j {0}; j < n && (upper || lower || hermitian); j++)
      for (int i {0}; i < j; i++)
        {
          const double aij {A[i + static_cast<size_t>(j) * n]}, aji {A[j + static_cast<size_t>(i) * n]};
          lower = lower && (aij == 0.);
          upper = upper && (aji == 0.);
          hermitian = hermitian && (aij == aji && aij * aij < diag[i] * diag[j]);
        }
    // 1-norm of A (norm1: the largest column sum of absolute values)
    double anorm {0.};
    for (int j {0}; j < n; j++)
      {
        double acc {0.};
        for (int i {0}; i < n; i++)
          acc += std::abs(A[i + static_cast<size_t>(j) * n]);
        if (std::isnan(acc))
          {
            anorm = acc;
            break;
          }
        anorm = std::max(anorm, acc);
      }
    std::vector<double> work(4 * static_cast<size_t>(std::max(n, 1)));
    std::vector<int> iwork(std::max(n, 1));
    int info {0};
    double rcon {0.};
    auto singular = [&](double r) { return (r + 1.0 == 1.0) || std::isnan(r); };
    std::copy_n(B, static_cast<size_t>(n) * nrhs, X);
    if (upper || lower)
      {
        const char* uplo {upper ? "U" : "L"};
        dtrcon_("1", uplo, "N", &n, A, &n, &rcon, work.data(), iwork.data(), &info);
        *rcond_out = rcon;
        if (info != 0 || singular(rcon))
          return 1;
        dtrtrs_(uplo, "N", "N", &n, &nrhs, A, &n, X, &n, &info);
        return info != 0;
      }
    std::vector<double> a(A, A + nn);
    if (hermitian)
      {
        dpotrf_("L", &n, a.data(), &n, &info);
        if (info == 0)
          {
            dpocon_("L", &n, a.data(), &n, &anorm, &rcon, work.data(), iwork.data(), &info);
            *rcond_out = rcon;
            if (info != 0 || singular(rcon))
              return 1;
            dpotrs_("L", &n, &nrhs, a.data(), &n, X, &n, &info);
            return info != 0;
          }
        std::copy_n(A, nn, a.begin());              // not positive definite: LU
      }
    std::vector<int> ipiv(std::max(n, 1));
    dgetrf_(&n, &n, a.data(), &n, ipiv.data(), &info);
    if (info != 0)
      return 1;
    dgecon_("1", &n, a.data(), &n, &anorm, &rcon, work.data(), iwork.data(), &info);
    *rcond_out = rcon;
    if (info != 0 || singular(rcon))
      return 1;
    dgetrs_("N", &n, &nrhs, a.data(), &n, ipiv.data(), X, &n, &info);
    return info != 0;
  }
}
