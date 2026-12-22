// This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
// Second-order estimation on monthly data with a quarterly average (docs/NONLINEAR_FILTERS.md, "Temporal aggregates").
// A monthly growth model. Investment is observed every month; output is published once a quarter, as the average of three months.
// NaN rows alone cannot say that: the quarterly figure is not the output of one month. The accumulator yq is the average of the
// last three months in EVERY month; the data file gives it in the third month of each quarter and NaN in the other two.
var y c k i a yq;
varexo e u;
parameters alpha beta delta gam rho;
alpha = 0.36; beta = 0.996; delta = 0.01; gam = 2; rho = 0.97;

model;
  c^(-gam) = beta*c(+1)^(-gam)*(alpha*exp(a(+1))*k^(alpha-1) + 1 - delta);
  k = i + (1-delta)*k(-1);
  y = exp(a)*k(-1)^alpha;
  c + i = y*exp(-u);
  a = rho*a(-1) + e;
  yq = (y + y(-1) + y(-2))/3;        // the accumulator: linear in levels, so exact at any order
end;

steady_state_model;
  a = 0;
  k = ((1/beta - 1 + delta)/alpha)^(1/(alpha-1));
  y = k^alpha; i = delta*k; c = y - i; yq = y;
end;

shocks;
  var e; stderr 0.02;
  var u; stderr 0.02;
end;

estimated_params;
  rho, beta_pdf, 0.95, 0.02;
  stderr e, inv_gamma_pdf, 0.02, 2;
  stderr yq, inv_gamma_pdf, 0.02, 2;
  stderr i, inv_gamma_pdf, 0.02, 2;
end;

estimated_params_init;
  rho, 0.97; stderr e, 0.02; stderr yq, 0.02; stderr i, 0.02;
end;

varobs yq i;
estimation(order=2, datafile='mixed_frequency_data.csv', filter_algorithm=nlkf, mode_compute=0, mh_replic=0, cova_compute=0);
