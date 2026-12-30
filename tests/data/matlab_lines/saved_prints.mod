var y c;
varexo e;
parameters rho;
rho = 0.5;
model;
y = rho*y(-1) + e;
c = 2*y;
end;
shocks; var e; stderr 1; end;
steady;
stoch_simul(order=1, irf=4, nograph);
acc = 0
for k = 1:40
  acc = acc + k*pi/7
  disp(acc)
end
options_.nograph = 1;
oo_.mine = [acc; acc^2]
q = oo_.var(1,1)
disp(oo_.dr.ghx)
format long
x = 1.5
warning('w')
printf('%g\n', q)

fprintf('');
