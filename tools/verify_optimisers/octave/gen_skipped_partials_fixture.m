% Octave 8.4 / Dynare 7.2 reference values for tests/test_skipped_partials.py (written to $FX_DIR/skipped_partials.mat; $FX_DIR also holds
% dpin.mat).  Run with Dynare's matlab folder and its build folder (MEX files) on the path, the control and statistics packages
% loaded; dpin.mat holds discretionary_policy_1.m's engine inputs at dennis_1_estim's first likelihood call.
pkg load control
rand('state', 11); randn('state', 12);
S = struct();
% disclyap_fast (MEX, doubling) and dlyapchol (SLICOT SB03OD) on random stable systems
for k = 1:6
  n = 2 + k; m = 1 + mod(k, 3);
  T = randn(n); T = 0.9*T/max(abs(eig(T)));
  R = randn(n, m); Q = randn(m); Q = Q*Q' + eye(m);
  S.(sprintf('lyT%d', k)) = T; S.(sprintf('lyR%d', k)) = R; S.(sprintf('lyQ%d', k)) = Q;
  [P, err] = disclyap_fast(T, R*Q*R', 1e-16);
  S.(sprintf('lyDB%d', k)) = P;
  chol_Q = R*chol(Q, 'lower'); R_P = dlyapchol(T, chol_Q);
  S.(sprintf('lySRS%d', k)) = R_P'*R_P;
  clear lyapunov_symm
  S.(sprintf('lyFP%d', k)) = lyapunov_symm(T, R*Q*R', 1e-10, 1-1e-6, 1e-15, 3, false);
end
% univariate_kalman_filter_d: a diffuse state (random walk) among stationary ones, three observables
n = 5; pp = 3;
T = [1 0 0 0 0; 0 0.5 0.2 0 0; 0 0 0.3 0 0.1; 0 0.1 0 0.8 0; 0 0.2 0 0 0.6];
R = randn(n, 3); Q = eye(3);
Pinf = diag([1 0 0 0 0]);
Pstar = lyapunov_symm(T(2:end,2:end), R(2:end,:)*Q*R(2:end,:)', 1e-10, 1-1e-6, 1e-15, [], false);
Pstar = blkdiag(0, Pstar);
Z = zeros(pp, n); Z(1, 4) = 1; Z(2, 1) = 1; Z(3, 3) = 1;          % observed states not in increasing order
Y = randn(pp, 30);
di = cell(1, 30); for t = 1:30, di{t} = 1:pp; end
[dLIK, dlik, a, Pst] = univariate_kalman_filter_d(di, Y, 1, 30, zeros(n,1), Pinf, Pstar, 1e-10, 1e-6, 0, T, R, Q, zeros(pp,1), Z, pp);
S.ukd_T = T; S.ukd_R = R; S.ukd_Q = Q; S.ukd_Pinf = Pinf; S.ukd_Pstar = Pstar; S.ukd_Z = Z; S.ukd_Y = Y;
S.ukd_dLIK = dLIK; S.ukd_dlik = dlik; S.ukd_a = a; S.ukd_P = Pst;
% kalman_filter with Zflag = 1 after that diffuse stage
s = size(dlik, 1);
[LIK, likk] = kalman_filter(Y, s+1, 30, a, Pst, 1e-10, 1e-6, false, 0, T, Q, R, zeros(pp), Z, n, pp, 3, 1, s, {}, false, false);
S.kfz_LIK = LIK; S.kfz_lik = likk; S.kfz_start = s;
% discretionary_policy_engine at dennis_1_estim's first likelihood evaluation
D = load(fullfile(getenv('FX_DIR'), 'dpin.mat'));
[H, G, info] = discretionary_policy_engine(D.Alag, D.A0, D.Alead, D.B, full(D.W), 2, D.beta, 3000, sqrt(eps), 1+1e-6, D.Hold);
S.dp_Alag = D.Alag; S.dp_A0 = D.A0; S.dp_Alead = D.Alead; S.dp_B = D.B; S.dp_W = full(D.W); S.dp_beta = D.beta; S.dp_Hold = D.Hold;
S.dp_H = H; S.dp_G = G;
% var_sample_moments' cross products (dsyrk / dgemm)
X = randn(40, 9); Yv = randn(40, 2);
S.vm_X = X; S.vm_Y = Yv; S.vm_YY = Yv'*Yv; S.vm_YX = Yv'*X; S.vm_XX = X'*X;
save('-v7', fullfile(getenv('FX_DIR'), 'skipped_partials.mat'), '-struct', 'S');
