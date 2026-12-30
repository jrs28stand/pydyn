// --+ options: json=compute, stochastic +--
var y x w u s;
varexo e1 e2 e3 e4 e5;
parameters a b c d f g h k m;
a = 0.5; b = 0.25; c = 0.1; d = 0.2; f = 0.3; g = 0.4; h = 0.6; k = 0.7; m = 0.9;
model;
[name='e1'] y = a*x + b*u(-1) + e1;
[name='e2'] diff(x) = c*diff(x(-1)) + d + 0.5*u + e2;
[name='e3', sample='2003Q1:2015Q4'] log(w) = k*log(w(-1)) + f*x(-1) + g + e3;
[name='e4'] u = h*u(-1) + diff(y(-1)) + e4;
[name='e5'] s = m*(x(-1) - u(-1)) + e5;
end;
verbatim;
  options_.noprint = true;
  T = 80; t = (1:T)';
  data = [2+cos(t*0.7)+0.01*t, 3+sin(t*1.3), 2+0.5*cos(t*2.1), sin(t*3.7)+0.2*cos(t), cos(t*0.45)];
  data(1:2, 2) = NaN; data(end, 1) = NaN; data(1:3, 5) = NaN;
  ds = dseries(data, dates('2000Q1'), {'y'; 'x'; 'w'; 'u'; 's'});
  p0 = M_.params; x = struct();
  d1 = dyn_ols(ds); x.p1 = M_.params; x.d1 = d1.data; x.n1 = d1.name; for e = {'e1', 'e2', 'e3', 'e4', 'e5'}
    o = oo_.ols.(e{1});
    x.(e{1}) = struct('beta', o.beta, 'stderr', o.stderr, 'tstat', o.tstat, 's2', o.s2, 'R2', o.R2, 'adjR2', o.adjR2, 'dw', o.dw, 'dof', o.dof, 'resid', o.resid.data, 'yhat', o.Yhat.data);
    x.(e{1}).pidx = o.param_idxs;
  end
  M_.params = p0;
  d2 = dyn_ols(ds, {}, {'e1'; 'e2'}, {'m1'; 'm2'}, {{'a'}; {'c'; 'd'}}); x.p2 = M_.params; x.d2 = d2.data;
  M_.params = p0;
  d3 = dyn_ols(ds, {'e1', 'yfit'; 'e3', 'wfit'}, {'e1'; 'e3'}); x.d3 = d3.data; x.n3 = d3.name; x.p3 = M_.params;
  M_.params = p0;
  d4 = dyn_ols(ds, {}, {'e1'}, {'m4'}, {}, dates('2004Q1'):dates('2012Q4')); x.p4 = M_.params; x.d4 = d4.data;
  M_.params = p0;
  d5 = sur(ds, {}, {'e1'; 'e5'}, 's1'); x.p5 = M_.params; x.S5 = M_.Sigma_e; o = oo_.sur.s1; x.s1 = struct('beta', o.beta, 'stderr', o.stderr, 'tstat', o.tstat, 's2', o.s2, 'R2', o.R2, 'adjR2', o.adjR2, 'dw', o.dw, 'dof', o.dof, 'resid', o.resid, 'yhat', o.Yhat.data); x.s1.pname = o.pname; x.d5 = d5.data;
  M_.params = p0;
  d6 = sur(ds, {'a'; 'c'; 'm'}, {'e1'; 'e2'; 'e5'}, 's2', true); x.p6 = M_.params; o = oo_.sur.s2; x.s2 = struct('beta', o.beta, 'stderr', o.stderr, 'tstat', o.tstat, 's2', o.s2, 'R2', o.R2, 'adjR2', o.adjR2, 'dw', o.dw, 'dof', o.dof, 'resid', o.resid, 'yhat', o.Yhat.data); x.s2.pname = o.pname;
  M_.params = p0;
  sur(ds, {}, {'e1'; 'e5'}, 's3', false, dates('2004Q1'):dates('2012Q4')); x.p7 = M_.params; o = oo_.sur.s3; x.s3 = struct('beta', o.beta, 'stderr', o.stderr, 'tstat', o.tstat, 's2', o.s2, 'R2', o.R2, 'adjR2', o.adjR2, 'dw', o.dw, 'dof', o.dof, 'resid', o.resid, 'yhat', o.Yhat.data); x.s3.pname = o.pname;
  save('-v7', 'out.mat', 'x');
end;
