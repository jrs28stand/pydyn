// This mod file test the bgp.write function by characterizing the Balanced Growth Path of the Solow model. This is done 10000 times in a Monte Carlo loop
// randomizing the initial guess of the nonlinear solver.

var Efficiency
    EfficiencyGrowth
    Population
    PopulationGrowth
    Output
    PhysicalCapitalStock ;

varexo e_x
       e_n ;

parameters alpha
	       delta
	       s
           rho_x
           rho_n
           EfficiencyGrowth_ss
           PopulationGrowth_ss ;

alpha = .33;
delta = .02;
s     = .20;
rho_x = .90;
rho_n = .95;
EfficiencyGrowth_ss = 1.01;
PopulationGrowth_ss = 1.01;

model;
    Efficiency = EfficiencyGrowth*Efficiency(-1);
    EfficiencyGrowth/EfficiencyGrowth_ss = (EfficiencyGrowth(-1)/EfficiencyGrowth_ss)^(rho_x)*exp(e_x);
    Population = PopulationGrowth*Population(-1);
    PopulationGrowth/PopulationGrowth_ss = (PopulationGrowth(-1)/PopulationGrowth_ss)^(rho_n)*exp(e_n);
    Output = PhysicalCapitalStock(-1)^alpha*(Efficiency*Population)^(1-alpha);
    PhysicalCapitalStock = (1-delta)*PhysicalCapitalStock(-1) + s*Output;
end;

verbatim;
bgp.write(M_);
n = M_.endo_nbr;
z = [linspace(0.8,1.3,n)'; linspace(0.99,1.02,n)'];
[F, J] = solow.bgpfun(z);
oo_.bgp.F = F; oo_.bgp.J = J;
options = optimset('Jacobian','on','TolFun',1e-8,'TolX',1e-8,'MaxIter',1000,'MaxFunEvals',100000);
[x, fval, exitflag, output] = fsolve(@solow.bgpfun, z, options);
oo_.bgp.x = x; oo_.bgp.fval = fval; oo_.bgp.exitflag = exitflag; oo_.bgp.iter = output.iterations;
end;
