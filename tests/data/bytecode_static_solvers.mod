@#define blk = ""
@#define algo = 13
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
Capital=30; Output=3; Labour=0.8; Consumption=2.5; Efficiency=1; efficiency=0; ExpectedTerm=-0.5; EfficiencyInnovation=0;
end;
steady(solve_algo=@{algo});
