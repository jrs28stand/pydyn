// Test preprocessor interface for extended path

var Capital, Output, Labour, Consumption, Efficiency, efficiency, ExpectedTerm;

varexo EfficiencyInnovation;

parameters beta, theta, tau, alpha, psi, delta, rho, effstar, sigma2;

/*
** Calibration
*/


beta    =  0.990;
theta   =  0.357;
tau     =  30.000;
alpha   =  0.450;
psi     =  -5.000;
delta   =  0.020;
rho     =  0.950;
effstar =  1.000;
sigma2  =  0.0004;

model;

  // Eq. n°1:
  efficiency = rho*efficiency(-1) + EfficiencyInnovation;

  // Eq. n°2:
  Efficiency = effstar*exp(efficiency);

  // Eq. n°3:
  Output = Efficiency*(alpha*(Capital(-1)^psi)+(1-alpha)*(Labour^psi))^(1/psi);

  // Eq. n°4:
  Consumption + Capital - Output - (1-delta)*Capital(-1);

  // Eq. n°5:
  ((1-theta)/theta)*(Consumption/(1-Labour)) - (1-alpha)*(Output/Labour)^(1-psi);

  // Eq. n°6:
  (Consumption^theta)*((1-Labour)^(1-theta)) - Consumption^(1/(1-tau))*ExpectedTerm(1);

  // Eq. n°7:
  ExpectedTerm = (beta*((((Consumption^theta)*((1-Labour)^(1-theta)))^(1-tau))/Consumption)*(alpha*((Output/Capital(-1))^(1-psi))+1-delta))^(1/(1-tau));

end;

steady_state_model;
efficiency = 0;
Efficiency = effstar;
// Compute steady state ratios.
Output_per_unit_of_Capital=((1/beta-1+delta)/alpha)^(1/(1-psi));
Consumption_per_unit_of_Capital=Output_per_unit_of_Capital-delta;
Labour_per_unit_of_Capital=(((Output_per_unit_of_Capital/Efficiency)^psi-alpha)/(1-alpha))^(1/psi);
Output_per_unit_of_Labour=Output_per_unit_of_Capital/Labour_per_unit_of_Capital;
Consumption_per_unit_of_Labour=Consumption_per_unit_of_Capital/Labour_per_unit_of_Capital;

// Compute steady state share of capital.
ShareOfCapital=alpha/(alpha+(1-alpha)*Labour_per_unit_of_Capital^psi);

/// Compute steady state of the endogenous variables.
Labour=1/(1+Consumption_per_unit_of_Labour/((1-alpha)*theta/(1-theta)*Output_per_unit_of_Labour^(1-psi)));
Consumption = Consumption_per_unit_of_Labour*Labour;
Capital = Labour/Labour_per_unit_of_Capital;
Output = Output_per_unit_of_Capital*Capital;
ExpectedTerm = (beta*((((Consumption^theta)*((1-Labour)^(1-theta)))^(1-tau))/Consumption)*(alpha*((Output/Capital)^(1-psi))+1-delta))^(1/(1-tau));
end;


shocks;
var EfficiencyInnovation = sigma2;
end;

steady;
options_.ep.stochastic.quadrature.nodes = 3;
extended_path(periods=4, solver_periods=25, order=2, tree=sparse);
ts1 = Simulated_time_series.data;
st1 = oo_.extended_path.status;
extended_path(periods=4, solver_periods=25, order=3, tree=sparse, integration=unscented);
ts2 = Simulated_time_series.data;
st2 = oo_.extended_path.status;
extended_path(periods=4, solver_periods=25, order=2, integration=stroud);
ts3 = Simulated_time_series.data;
st3 = oo_.extended_path.status;
extended_path(periods=4, solver_periods=25, order=2, hybrid=0, integration=unscented);
ts7 = Simulated_time_series.data;
st7 = oo_.extended_path.status;
extended_path(periods=4, solver_periods=25, order=2, hybrid, integration=unscented);
ts4 = Simulated_time_series.data;
st4 = oo_.extended_path.status;
dr4 = oo_.dr;
extended_path(periods=4, solver_periods=25, order=2, hybrid, tree=sparse, integration=unscented);
ts5 = Simulated_time_series.data;
st5 = oo_.extended_path.status;
extended_path(periods=4, solver_periods=25, order=1, hybrid, tree=sparse, integration=unscented);
ts6 = Simulated_time_series.data;
st6 = oo_.extended_path.status;
options_.ep.stochastic.order = 0;
options_.ep.stochastic.hybrid_order = 0;
options_.ep.periods = 25;
oo0 = oo_;
Sim = extended_path_mc([], 5, 3, [], options_, M_, oo_);
mc_innovations = Sim.innovations;
mc_data = Sim.data;
mc_info = Sim.info;
same_oo = isequal(oo0, oo_);
