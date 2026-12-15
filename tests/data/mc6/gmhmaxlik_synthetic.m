% The calls of gmhmaxlik.m (Dynare 7.2, Octave 8.4) whose output is gmhmaxlik_synthetic_octave.txt: octave-cli gmhmaxlik_synthetic.m
1;
function f = obj(x)
  m = [0.4; -0.2; 1.1];
  d = x - m;
  f = 0.5*(d(1)*d(1)/0.04 + d(2)*d(2)/0.09 + d(3)*d(3)/0.25) + 0.3*d(1)*d(2) + 0.1*d(2)*d(3)*d(3);
end
function pr(name, pm, H, sc, mv, fc)
  printf('%s|%s|%s|%s|%d|%s\n', name, strjoin(arrayfun(@num2hex, pm(:)', 'UniformOutput', false), ','), strjoin(arrayfun(@num2hex, H(:)', 'UniformOutput', false), ','), num2hex(sc), fc, num2hex(mv));
end
src = getenv('DYNARE_SRC');   % the Dynare 7.2 source tree
addpath([src '/matlab']); addpath([src '/matlab/optimization']); addpath([src '/matlab/utilities/general']);
more off
base.iterations = 3; base.number = 20000; base.nclimb = 200000; base.nscale = 200000; base.target = 1/3; base.silent = true; base.console_mode = false;
x0 = [0.3; 0.1; 0.9];
bounds = [-5 5; -5 5; -5 5];
ps = [0.5; 0.3; Inf];
Hprev = [30 -3 0; -3 12 0; 0 0 4];
cases = {
 'c1', 11, x0, [], 0.4, bounds, ps, "'NumberOfMh',2,'ncov-mh',200,'nscale-mh',700,'nclimb-mh',50";
 'c2', 12, x0, Hprev, 0.3, bounds, ps, "'NumberOfMh',1,'ncov-mh',300,'nscale-mh',1000,'nclimb-mh',200";
 'c3', 13, x0, Hprev, 0.5, bounds, ps, "'NumberOfMh',2,'ncov-mh',150,'nscale-mh',600,'nclimb-mh',100,'InitialCovarianceMatrix','identity','AcceptanceRateTarget',0.25";
 'c4', 14, x0, [], 0.4, bounds, ps, "'NumberOfMh',3,'ncov-mh',100,'nscale-mh',500,'nclimb-mh',0,'InitialCovarianceMatrix','prior'";
 'c5', 15, x0, [], 0.4, [0.2 0.6; -0.3 0.3; 0.7 1.3], ps, "'NumberOfMh',2,'ncov-mh',200,'nscale-mh',500,'nclimb-mh',400";
 'c6', 16, x0, Hprev, 0.4, bounds, ps, "'NumberOfMh',2,'ncov-mh',400,'nscale-mh',8000,'nclimb-mh',1000,'InitialCovarianceMatrix','previous','AcceptanceRateTarget',0.44";
 'c7', 17, x0, [], 0.4, bounds, ps, "'NumberOfMh',2.5,'ncov-mh',120,'nscale-mh',500,'nclimb-mh',30";
 'c9', 19, x0, [], 50, bounds, ps, "'NumberOfMh',1,'ncov-mh',100,'nscale-mh',1000,'nclimb-mh',100";
 'c10', 20, x0, [], 0.4, bounds, ps, "'NumberOfMh',1,'ncov-mh',50,'nscale-mh',500,'nclimb-mh',60000";
 'c11', 21, x0, [], 0.4, bounds, ps, "'InitialCovarianceMatrix','previous'";
 'c12', 22, x0, [], 0.4, bounds, ps, "'AcceptanceRateTarget',2";
 'c13', 23, x0, [], 0.4, bounds, ps, "'NumberOfMh',1,'ncov-mh',50,'nscale-mh',500,'nclimb-mh',20,'foo',3";
 'c14', 24, x0, [], 0.4, bounds, ps, "'InitialCovarianceMatrix','foo'";
 'c15', 25, x0, [], 0.4, bounds, [NaN; 0.3; 1], "'NumberOfMh',1,'ncov-mh',50,'nscale-mh',500,'nclimb-mh',20";
 'c16', 26, x0, [], 0.4, bounds, ps, "'NumberOfMh',0,'ncov-mh',50,'nscale-mh',500,'nclimb-mh',20";
 'c17', 27, x0, [], 2.0, [0.25 0.45; -0.1 0.3; 0.85 1.0], ps, "'NumberOfMh',1,'ncov-mh',100,'nscale-mh',500,'nclimb-mh',3000";
 'c18', 28, x0, [], 0.4, bounds, ps, "'NumberOfMh',2,'ncov-mh',60,'nscale-mh',500,'nclimb-mh',100,'InitialCovarianceMatrix','identity'";
 'c8', 18, x0, [], 0.4, bounds, ps, "'NumberOfMh',1,'ncov-mh',100,'nscale-mh',2000,'nclimb-mh',2000";
};
for k = 1:rows(cases)
  c = cases(k,:);
  rand('state', c{2}); randn('state', c{2});
  try
    [pm, H, sc, mv, fc] = gmhmaxlik(@obj, c{3}, c{4}, c{5}, c{6}, c{7}, base, c{8});
    pr(c{1}, pm, H, sc, mv, fc);
  catch e
    printf('%s|ERR|%s\n', c{1}, e.message);
  end
end
