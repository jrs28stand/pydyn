var y i pi ;

parameters a1 a2 a3 a4 a5;

a1 = -.5;
a2 =  .1;
a3 =  .9;
a4 = 1.5;
a5 = 0.5;

model;

y = y(1)*(i/pi(1))^a1;

pi = (y^a2)*(pi(1)^a3);

i = (pi^a4)*(y^a5);

end;

verbatim;
bgp.write(M_);
n = M_.endo_nbr;
z = [linspace(0.8,1.3,n)'; linspace(0.99,1.02,n)'];
[F, J] = nk.bgpfun(z);
oo_.bgp.F = F; oo_.bgp.J = J;
options = optimset('Jacobian','on','TolFun',1e-8,'TolX',1e-8,'MaxIter',1000,'MaxFunEvals',100000);
[x, fval, exitflag, output] = fsolve(@nk.bgpfun, z, options);
oo_.bgp.x = x; oo_.bgp.fval = fval; oo_.bgp.exitflag = exitflag; oo_.bgp.iter = output.iterations;
end;
