% Octave 8.4 references for tests/test_reflapack.py (pydyn.reflapack against Octave's own operators)
addpath('/home/claude/dl/src72/matlab');
addpath('/home/claude/dl/src72/build-octave'); addpath('/home/claude/dl/src72/matlab/matrix_solver'); addpath('/home/claude/dl/src72/matlab/estimation'); addpath('/home/claude/dl/src72/matlab/distributions');
rand('state', 7); randn('state', 7);
S = struct();
% products: A*B, A'*B, A*B', X*X' (dsyrk), row*matrix, matrix*vector
A = randn(7,5); B = randn(5,6); C = randn(7,6); v = randn(5,1); r = randn(1,7);
S.A = A; S.B = B; S.C = C; S.v = v; S.r = r;
S.AB = A*B; S.AtC = A'*C; S.ABt = A*C(1:6,1:5)'; S.Bt = C(1:6,1:5); S.AAt = A*A'; S.Av = A*v; S.rA = r*A;
% mldivide: full, upper, lower, symmetric positive definite, near singular
F = randn(6); U = triu(randn(6)) + 3*eye(6); L = tril(randn(6)) + 3*eye(6); G = randn(9,6); P = G'*G + eye(6);
N = [1 2 3; 4 5 6; 7 8 9+1e-14]; b6 = randn(6,2); b3 = [1;2;3.5];
S.F = F; S.U = U; S.L = L; S.P = P; S.N = N; S.b6 = b6; S.b3 = b3;
S.xF = F\b6; S.xU = U\b6; S.xL = L\b6; S.xP = P\b6; S.xN = N\b3; S.xUt = U'\b6;
S.rcF = rcond(F); S.rcP = rcond(P); S.rcU = rcond(U);
S.iF = inv(F); S.iP = inv(P);
[R, p] = chol(P); S.cholP = R;
% qr (full Q), schur, ordschur, ordeig
Jq = randn(8,3); [Q, ~] = qr(Jq); S.Jq = Jq; S.Q = Q;
M = randn(6); M(1,2) = 0.9; [Us, Ts] = schur(M); S.M = M; S.Us = Us; S.Ts = Ts; S.eM = ordeig(Ts);
sel = abs(ordeig(Ts)) > 1; [Uo, To] = ordschur(Us, Ts, sel); S.sel = double(sel); S.Uo = Uo; S.To = To;
% mjdgges
E = randn(7); D = randn(7);
[ss, tt, w, sdim, ev, info] = mjdgges(E, D, 1+1e-6, 1e-6); S.E = E; S.D = D; S.ss = ss; S.tt = tt; S.w = w; S.sdim = sdim;
S.evr = real(ev); S.evi = imag(ev);
% lyapunov_symm: stable with complex pairs, and with a unit root
T1 = randn(6); T1 = 0.95*T1/max(abs(eig(T1))); R1 = randn(6,2); Q1 = [1 .3; .3 2];
S.T1 = T1; S.QQ1 = R1*Q1*R1'; S.P1 = lyapunov_symm(T1, S.QQ1, 1e-10, 1-1e-6, 1e-15, [], 0);
T2 = blkdiag(1, 0.5*T1(1:4,1:4)/max(abs(eig(T1(1:4,1:4))))); T2(1,3) = 0.2; R2 = randn(5,2);
S.T2 = T2; S.QQ2 = R2*Q1*R2'; S.P2 = lyapunov_symm(T2, S.QQ2, 1e-10, 1-1e-6, 1e-15, [], 0);
% elementary functions (Octave: the C library)
xs = [0.001 0.37 0.5 1.0002 1.7 2.5 13.25 1e3 3e7];
S.xs = xs; S.logx = log(xs); S.expx = exp(-xs/10); S.gammalnx = gammaln(xs); S.gammax = gamma(xs(1:6));
[S.wshape, S.wscale] = weibull_specification(1.4, 0.5^2, 0);
[S.wshape2, S.wscale2] = weibull_specification(0.8, 0.3^2, 0.1);
save('-mat7-binary', '/home/claude/work_fid/tests/data/reflapack_octave.mat', '-struct', 'S');
