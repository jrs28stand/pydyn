/*
 * This file is part of pydyn.
 *
 * It replaces mex/sources/k_order_welfare/objective_m.cc of Dynare 7.2 (Copyright (C) 2021-2026 Dynare Team,
 * https://www.dynare.org), modified in 2026, and is meant to be compiled together with Dynare's libkorder and
 * k_order_welfare sources.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of
 * the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
 * the GNU General Public License (file LICENSE) for details.
 */
/* Dynare's ObjectiveMFile calls the <fname>.objective.static_* functions the preprocessor writes; here the residual and
   the derivatives of the planner objective (orders 1 to k, at the steady state) are computed in Python and handed over
   through pydyn_objective_set() before KordwDynare::calcDerivativesAtSteady() runs (k_order_welfare in
   korder_capi.cc).  The tensors are filled as Dynare fills them: s[i] = dynToDynpp[column], one entry per
   (equation, sorted index) of the preprocessor's sparse output. */
#include <algorithm>
#include <utility>

#include "dynare_exception.hh"
#include "objective_m.hh"

namespace
{
struct Precomputed
{
  double resid {0.};
  int order {0};
  std::vector<int> nnz;
  std::vector<int> cols; // per order o: nnz[o-1]*o column indices (0-based, declaration order), concatenated
  std::vector<double> vals;
  bool sort_keys {true};
} pre;
}

/* Called by pydyn_korder_welfare before the welfare approximation (not thread-safe: the Python side serialises calls).
   sort_keys=0 reproduces Dynare 7.2, whose objective_m.cc asserts that the mapped index is sorted (and so aborts
   MATLAB/Octave when the decision-rule order of the variables differs from their declaration order). */
extern "C" void
pydyn_objective_set(double resid, int order, const int* nnz, const int* cols, const double* vals,
                    int sort_keys)
{
  pre.resid = resid;
  pre.order = order;
  pre.nnz.assign(nnz, nnz + order);
  size_t ncols {0}, nvals {0};
  for (int o {1}; o <= order; o++)
    {
      ncols += static_cast<size_t>(nnz[o - 1]) * o;
      nvals += nnz[o - 1];
    }
  pre.cols.assign(cols, cols + ncols);
  pre.vals.assign(vals, vals + nvals);
  pre.sort_keys = sort_keys != 0;
}

ObjectiveMFile::ObjectiveMFile(const std::string& modName, int kOrder_arg,
                               const mxArray* objective_g1_sparse_rowval_mx_arg,
                               const mxArray* objective_g1_sparse_colval_mx_arg,
                               const mxArray* objective_g1_sparse_colptr_mx_arg,
                               std::vector<const mxArray*> objective_gN_sparse_indices_arg) :
    ObjectiveMFilename {modName + ".objective.static"},
    kOrder {kOrder_arg},
    objective_g1_sparse_rowval_mx {objective_g1_sparse_rowval_mx_arg},
    objective_g1_sparse_colval_mx {objective_g1_sparse_colval_mx_arg},
    objective_g1_sparse_colptr_mx {objective_g1_sparse_colptr_mx_arg},
    objective_gN_sparse_indices {std::move(objective_gN_sparse_indices_arg)}
{
}

void
ObjectiveMFile::eval(const Vector& y, [[maybe_unused]] const Vector& x,
                     [[maybe_unused]] const Vector& modParams, Vector& residual,
                     const std::vector<int>& dynToDynpp,
                     TensorContainer<FSSparseTensor>& derivatives) const
{
  if (pre.order < kOrder)
    throw DynareException(__FILE__, __LINE__,
                          "the planner objective's derivatives were not given up to the order of approximation");
  residual[0] = pre.resid;
  size_t c {0}, v {0};
  for (int o {1}; o <= kOrder; o++)
    {
      IntSequence s(o, 0);
      auto tensor = std::make_unique<FSSparseTensor>(o, y.length(), 1);
      for (int k {0}; k < pre.nnz[o - 1]; k++)
        {
          for (int i {0}; i < o; i++)
            s[i] = dynToDynpp[pre.cols[c + static_cast<size_t>(k) * o + i]];
          if (o > 1 && !s.isSorted())
            {
              if (!pre.sort_keys)
                throw DynareException(__FILE__, __LINE__,
                                      "objective_m.cc: Assertion `s.isSorted()' failed (Dynare 7.2 aborts "
                                      "MATLAB/Octave here)");
              s.sort();
            }
          tensor->insert(s, 0, pre.vals[v + k]);
        }
      c += static_cast<size_t>(pre.nnz[o - 1]) * o;
      v += pre.nnz[o - 1];
      derivatives.insert(std::move(tensor));
    }
}
