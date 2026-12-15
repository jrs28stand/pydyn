1;
function f = phi(x, q, a, c)
  f = sum(0.25*x.*x.*x.*x + 0.5*q.*x.*x + a.*x) + c*x(1)*x(2);
end
function g = grd(x, q, a, c)
  g = x.*x.*x + q.*x + a;
  g(1) += c*x(2); g(2) += c*x(1);
end
load cases.mat
R = cell(1, ncases);
for k = 1:ncases
  q = eval(sprintf('q%d',k)); a = eval(sprintf('a%d',k)); c = eval(sprintf('c%d',k)); x0 = eval(sprintf('x0%d',k));
  [x, obj, info, iter, nf, lambda] = sqp(x0, {@(x) phi(x,q,a,c), @(x) grd(x,q,a,c)}, [], {@(x) 9 - sum(x.*x), @(x) -2*x'});
  R{k} = struct('x', x, 'obj', obj, 'info', info, 'iter', iter, 'nf', nf);
end
results = R;
save('-mat7-binary','octave.mat','results');
