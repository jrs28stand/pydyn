var y z s a w;
varexo e n v;
parameters beta rho rhow kap;
beta = 0.9; rho = 0.8; rhow = 0.5; kap = 0.3;
model(linear);
y = beta*y(+1) + z + kap*w;
z = rho*z(-1) + e;
s = z + n;
a = y - y(-1);
w = rhow*w(-1) + v;
end;
shocks;
var e; stderr 1;
var n; stderr 0.7;
var v; stderr 0.4;

end;

varobs s w;
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph,irf_shocks=(v,e));
