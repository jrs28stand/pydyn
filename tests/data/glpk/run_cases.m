load cases.mat
R = cell(1, ncases);
for k = 1:ncases
  Ain = eval(sprintf('A%d', k)); bin = eval(sprintf('b%d', k));
  [m, n] = size(Ain);
  gamma = eye(m);
  Atmp = [Ain, gamma]; ctmp = [zeros(n,1); ones(m,1)];
  lb = [-Inf(n,1); zeros(m,1)]; ctype = repmat("L", m, 1);
  [P, FMIN, status] = glpk(ctmp, Atmp, bin, lb, [], ctype);
  R{k} = struct('P', P, 'fmin', FMIN, 'status', status);
end
results = R;
save('-mat7-binary', 'octave.mat', 'results');
