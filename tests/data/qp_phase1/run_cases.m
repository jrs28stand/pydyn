load cases.mat
R = cell(1, ncases);
for k = 1:ncases
  H = eval(sprintf('H%d',k)); q = eval(sprintf('q%d',k)); A = eval(sprintf('A%d',k)); b = eval(sprintf('b%d',k)); x0 = eval(sprintf('x0%d',k));
  [x, obj, info, lambda] = qp(x0, H, q, [], [], [], [], b, A, []);
  R{k} = struct('x', x, 'obj', obj, 'info', info.info, 'solveiter', info.solveiter, 'lambda', lambda);
end
results = R;
save('-mat7-binary','octave.mat','results');
