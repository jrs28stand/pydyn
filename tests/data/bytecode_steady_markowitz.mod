@#define blk = ""
@#define smk = 50
var Capital, Output, Labour, Consumption, Efficiency, efficiency, ExpectedTerm;

varexo EfficiencyInnovation;

parameters beta, theta, tau, alpha, psi, delta, rho, effstar, sigma2;

beta    =   0.9900;
theta   =   0.3570;
tau     =   2.0000;
alpha   =   0.4500;
psi     =  -0.1000;
delta   =   0.0200;
rho     =   0.8000;
effstar =   1.0000;
sigma2  =   0;

model(@{blk}bytecode,cutoff=0);

  // Eq. n 1:
  efficiency = rho*efficiency(-1) + EfficiencyInnovation;

  // Eq. n 2:
  Efficiency = effstar*exp(efficiency);

  // Eq. n 3:
  Output = Efficiency*(alpha*(Capital(-1)^psi)+(1-alpha)*(Labour^psi))^(1/psi);

  // Eq. n 4:
  Capital = Output-Consumption + (1-delta)*Capital(-1);

  // Eq. n 5:
  ((1-theta)/theta)*(Consumption/(1-Labour)) - (1-alpha)*(Output/Labour)^(1-psi);

  // Eq. n 6:
  (((Consumption^theta)*((1-Labour)^(1-theta)))^(1-tau))/Consumption  = ExpectedTerm(1);

  // Eq. n 7:
  ExpectedTerm = beta*((((Consumption^theta)*((1-Labour)^(1-theta)))^(1-tau))/Consumption)*(alpha*((Output/Capital(-1))^(1-psi))+(1-delta));

end;
initval;
Capital=19.281720401226213;
Output=1.6492975501957421;
Labour=0.31955986484690663;
Consumption=1.2636631421712166;
Efficiency=1;
efficiency=0;
ExpectedTerm=0.93240024927941101;
EfficiencyInnovation=0;
end;
steady(solve_algo=4);
endval;
Capital=22.173978461410144;
Output=1.8966921827251033;
Labour=0.36749384457394257;
Consumption=1.453212613496899;
Efficiency=1.1499999999999999;
efficiency=0;
ExpectedTerm=1.0722602866713227;
EfficiencyInnovation=0.02;
end;
perfect_foresight_setup(periods=40);
perfect_foresight_solver(steady_solve_algo=5, steady_markowitz=@{smk});
