% Helper for tools/second_order_refs.py --kernels: inputs and outputs of the MEX kernels of dyn_second_order_solver.m and of the
% Octave operators it uses, under Octave 8.4 + Dynare 7.2's mex files.  This file is part of pydyn (GPL-3.0-or-later).
function second_order_kernels_ref(outfile)
  rand('state', 7); randn('state', 7);
  S = struct();
  % gensylv (order 2): n = 7 equations, m = 3 predetermined variables, B with zero columns for the static variables
  n = 7; m = 3;
  S.sy_A = randn(n) + 3*eye(n); S.sy_B = randn(n); S.sy_C = 0.4*randn(m); S.sy_D = randn(n, m^2);
  S.sy_X = gensylv(2, S.sy_A, S.sy_B, S.sy_C, S.sy_D);
  S.sy_B2 = randn(n, n-2);                                   % zero_cols = 2
  S.sy_X2 = gensylv(2, S.sy_A, S.sy_B2, S.sy_C, S.sy_D);
  % A_times_B_kronecker_C
  S.ak_A = randn(5, 12); S.ak_B = randn(4, 3); S.ak_C = randn(3, 2);
  S.ak_ABC = A_times_B_kronecker_C(S.ak_A, S.ak_B, S.ak_C);
  S.ak_A2 = randn(5, 16);
  S.ak_AB = A_times_B_kronecker_C(S.ak_A2, S.ak_B);
  % sparse_hessian_times_B_kronecker_C (the Hessian has the symmetric pattern of a Dynare Hessian)
  nk = 6; H = zeros(4, nk*nk);
  for r = 1:4
    for t = 1:5
      p = randi(nk); q = randi(nk); v = randn;
      H(r, p+(q-1)*nk) = v; H(r, q+(p-1)*nk) = v;
    end
  end
  S.sh_H = sparse(H); S.sh_B = randn(nk, 3); S.sh_C = randn(nk, 2);
  S.sh_BB = sparse_hessian_times_B_kronecker_C(S.sh_H, S.sh_B, 1);
  S.sh_BC = sparse_hessian_times_B_kronecker_C(S.sh_H, S.sh_B, S.sh_C, 1);
  % Octave's operators: full*full (DGEMM, DGEMV, DDOT), sparse*full, A\B for the matrix types it probes
  S.mt_A = randn(6, 5); S.mt_B = randn(5, 4); S.mt_AB = S.mt_A * S.mt_B;
  S.mt_v = randn(5, 1); S.mt_Av = S.mt_A * S.mt_v;
  S.mt_r = randn(1, 6); S.mt_rA = S.mt_r * S.mt_A;
  S.mt_r5 = randn(1, 5); S.mt_rv = S.mt_r5 * S.mt_v;
  Sp = sprandn(6, 5, 0.4); S.sm_S = full(Sp); S.sm_SB = Sp * S.mt_B;
  n = 9; B = randn(n, 4);
  S.ld_B = B;
  S.ld_full = randn(n) + 2*eye(n);             S.ld_full_X = S.ld_full \ B;
  U = triu(randn(n)) + 3*eye(n);               S.ld_upper = U; S.ld_upper_X = U \ B;
  L = tril(randn(n)) + 3*eye(n);               S.ld_lower = L; S.ld_lower_X = L \ B;
  M = randn(n); M = M*M' + n*eye(n);           S.ld_spd = M; S.ld_spd_X = M \ B;
  D = diag(1 + rand(n, 1));                    S.ld_diag = D; S.ld_diag_X = D \ B;
  N = randn(n); N = N + N'; N(1,1) = 0;        S.ld_sym = N; S.ld_sym_X = N \ B;     % symmetric but not positive definite
  save('-mat7-binary', outfile, '-struct', 'S');
end
