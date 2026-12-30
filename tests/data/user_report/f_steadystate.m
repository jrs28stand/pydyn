function [ys, params, check] = f_steadystate(ys, exo, M_, options_)
  params = M_.params; check = 0;
  c = 2; fun = @(x) (x(1)-c)^2 + (x(2)+1)^4 + abs(x(1)*x(2))/10;
  [x, fval, flag, out] = fminsearch(fun, [0.3; 0.7], optimset('TolX',1e-8,'TolFun',1e-9,'MaxIter',500));
  y1 = fminsearch(@(z) (z-0.3)^2, 1);
  a = conv([1 2 3.5], [0.1; -0.7]); 
  ys = [x; fval; flag; out.iterations; out.funcCount; length(out.message); y1; a(:); size(a)'; conv([1 2 3 4],[1 1 1],'same')'; conv([1 2 3 4],[1 -1],'valid')'];
end
