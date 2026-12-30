var c k x;

parameters alpha gam delta beta ;

alpha=0.5;
gam=0.5;
delta=0.02;
beta=0.05;

model;
x = x(-1)*1.02;
c + k - x^(1-alpha)*k(-1)^alpha - (1-delta)*k(-1);
c^(-gam) - (1+beta)^(-1)*(alpha*x(+1)^(1-alpha)*k^(alpha-1) + 1 - delta)*c(+1)^(-gam);
end;

verbatim;
bgp.write(M_);
n = M_.endo_nbr;
z = [linspace(0.8,1.3,n)'; linspace(0.99,1.02,n)'];
[F, J] = ramsey.bgpfun(z);
oo_.bgp.F = F; oo_.bgp.J = J;
options = optimset('Jacobian','on','TolFun',1e-8,'TolX',1e-8,'MaxIter',1000,'MaxFunEvals',100000);
[x, fval, exitflag, output] = fsolve(@ramsey.bgpfun, z, options);
oo_.bgp.x = x; oo_.bgp.fval = fval; oo_.bgp.exitflag = exitflag; oo_.bgp.iter = output.iterations;
end;
