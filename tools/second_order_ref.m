% Helper for tools/second_order_refs.py: runs a .mod file under Dynare 7.2 (Octave) and saves the second-order decision rules
% (oo_.dr.ghxx ... fuu), the inputs of dyn_second_order_solver.m (g1, g2 as Dynare evaluates them) and what pydyn needs to
% replay the solver.  This file is part of pydyn (GPL-3.0-or-later).
function second_order_ref(modfile, outfile)
  global M_ oo_ options_
  dynare(modfile, 'console', 'nograph');
  dr = oo_.dr;
  S = struct();
  for f = {'ghx','ghu','ghxx','ghxu','ghuu','ghs2','fuu','order_var','ys','eigval','exo_det_length','ghud','ghxud','ghuud','ghudud'}
    if isfield(dr, f{1}), S.(f{1}) = dr.(f{1}); end
  end
  S.params = M_.params;
  S.Sigma_e = M_.Sigma_e;
  S.lead_lag_incidence = M_.lead_lag_incidence;
  S.k_order_solver = double(options_.k_order_solver);
  S.nstatic = M_.nstatic; S.npred = M_.npred; S.nboth = M_.nboth; S.nfwrd = M_.nfwrd;
  if options_.order == 2 && ~options_.k_order_solver
    dyn_endo_ss = repmat(dr.ys, 3, 1);
    exo_ss = [oo_.exo_steady_state; oo_.exo_det_steady_state];
    [g1, T_order, T] = feval([M_.fname '.dynamic_g1'], dyn_endo_ss, exo_ss, M_.params, dr.ys, ...
                             M_.dynamic_g1_sparse_rowval, M_.dynamic_g1_sparse_colval, M_.dynamic_g1_sparse_colptr);
    g2_v = feval([M_.fname '.dynamic_g2'], dyn_endo_ss, exo_ss, M_.params, dr.ys, T_order, T);
    g2 = build_two_dim_hessian(M_.dynamic_g2_sparse_indices, g2_v, size(g1, 1), size(g1, 2));
    S.g1 = full(g1);
    [i, j, v] = find(g2);
    S.g2 = [i(:), j(:), v(:)];
    S.g2_size = size(g2);
  end
  save('-mat7-binary', outfile, '-struct', 'S');
end
