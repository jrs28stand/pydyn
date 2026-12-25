/*
 * Matching impulse responses to a policy rate shock and to a term premium shock with a small New Keynesian model.
 *
 * The model has an IS curve with habits, a Phillips curve with indexation, an interest rate rule with smoothing and a ten-year
 * yield that is the average expected policy rate plus a term premium.  The premium matters for spending: a share omega of
 * borrowing is priced off the long end, so that a higher premium lowers demand and inflation and the policy rate falls in response.
 *
 * Data: nk_term_premium_irfs.csv has the "empirical" responses of output, inflation, the policy rate and the ten-year yield to
 * both shocks for 16 quarters, with their standard errors.  They are NOT estimates from actual data: make_irfs.py simulates them from
 * this model with other parameter values, adds smooth noise and sets the standard errors.  Put your own VAR or local projection
 * responses in the same layout to use the file.
 *
 * Units: output in percent, inflation and interest rates in annualised percentage points.  Both shocks are scaled to 0.25 points on
 * impact, in the data and in the model, so the size of the shocks is not estimated.
 *
 * What to look at:
 *  - matched_irfs: which responses are matched, at which quarters, and with which weights (here one over the variance, the usual choice);
 *  - output and inflation are matched from quarter 2 on: the usual timing restriction of a VAR sets their first response to a policy shock
 *    to zero, which this model does not impose;
 *  - the first command is the frequentist estimate, the second the Bayesian one with the same responses.
 *
 * Run it with
 *      import pydyn
 *      r = pydyn.dynare("nk_term_premium.mod")
 *      print(r.mom_report)                          # the text Dynare prints
 *      r.oo_["mom"]["posterior"]["optimization"]    # numbers, under Dynare's names
 * or unchanged in Dynare 7.2 (MATLAB or Octave).
 */

var y pi i rl tp i_ann pi_ann rl_ann;
varexo eps_i eps_tp;
parameters beta h sigma iota kappa rho_i phi_pi phi_y omega rho_tp D;

beta   = 0.995;
D      = 40;             // maturity of the long yield, quarters
h      = 0.6;
sigma  = 0.5;
iota   = 0.3;
kappa  = 0.03;
rho_i  = 0.8;
phi_pi = 1.5;
phi_y  = 0.05;
omega  = 0.5;
rho_tp = 0.8;

model(linear);
[name='IS curve: the policy rate and the term premium']
y = h/(1+h)*y(-1) + 1/(1+h)*y(+1) - sigma*(1-h)/(1+h)*(i + omega*tp - pi(+1));
[name='Phillips curve']
pi = iota/(1+beta*iota)*pi(-1) + beta/(1+beta*iota)*pi(+1) + kappa*y;
[name='Interest rate rule']
i = rho_i*i(-1) + (1-rho_i)*(phi_pi*pi + phi_y*y) + eps_i/16;
[name='Term premium']
tp = rho_tp*tp(-1) + eps_tp/16;
[name='Long yield: expectations component plus premium']
rl = i/D + (1-1/D)*(rl(+1) - tp(+1)) + tp;
i_ann = 4*i;
pi_ann = 4*pi;
rl_ann = 4*rl;
end;

// a shock of one is 1/16 of a point per quarter, 0.25 points at an annual rate
shocks;
var eps_i  = 1;
var eps_tp = 1;
end;

steady;
check;

varobs y pi_ann i_ann rl_ann;

// ---- the empirical responses: columns y, pi, i, rl to the policy shock, then to the premium shock; then the standard errors
irfs = importdata('nk_term_premium_irfs.csv');
dat  = @(first, j) irfs.data(first:16, 1+j);
wgt  = @(first, j) 1./irfs.data(first:16, 9+j).^2;

matched_irfs;
var y;      varexo eps_i;  periods 2:16; values (dat(2,1)); weights (wgt(2,1));
var pi_ann; varexo eps_i;  periods 2:16; values (dat(2,2)); weights (wgt(2,2));
var i_ann;  varexo eps_i;  periods 2:16; values (dat(2,3)); weights (wgt(2,3));
var rl_ann; varexo eps_i;  periods 1:16; values (dat(1,4)); weights (wgt(1,4));
var y;      varexo eps_tp; periods 2:16; values (dat(2,5)); weights (wgt(2,5));
var pi_ann; varexo eps_tp; periods 2:16; values (dat(2,6)); weights (wgt(2,6));
var i_ann;  varexo eps_tp; periods 1:16; values (dat(1,7)); weights (wgt(1,7));
var rl_ann; varexo eps_tp; periods 2:16; values (dat(2,8)); weights (wgt(2,8));
end;

// ---- frequentist: start value, lower bound, upper bound
estimated_params;
h,      0.6,   0,     0.98;
sigma,  0.5,   0.01,  5;
kappa,  0.03,  0.001, 0.5;
rho_i,  0.8,   0,     0.98;
phi_pi, 1.5,   1.01,  5;
omega,  0.5,   0,     5;
rho_tp, 0.8,   0,     0.98;
end;

method_of_moments(mom_method = irf_matching, mode_compute = 4, additional_optimizer_steps = [4]);

// ---- Bayesian: the same responses with priors
estimated_params(overwrite);
h,      beta_pdf,      0.6,  0.1;
sigma,  gamma_pdf,     0.5,  0.2;
kappa,  gamma_pdf,     0.05, 0.03;
rho_i,  beta_pdf,      0.75, 0.1;
phi_pi, normal_pdf,    1.5,  0.25;
omega,  gamma_pdf,     0.5,  0.25;
rho_tp, beta_pdf,      0.75, 0.1;
end;

method_of_moments(mom_method = irf_matching, mode_compute = 4, mode_check,
                  mh_replic = 5000, mh_nblocks = 2, mh_jscale = 0.6);
