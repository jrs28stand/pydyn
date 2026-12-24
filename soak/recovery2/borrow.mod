// Small model: consumption and saving with a borrowing limit, three shocks (income, transfer, tightness of the limit).
// The bound binds in the reference regime; it is slack when the household saves out of good income.
// From Dynare's tests/occbin/model_borrcon/borrcon.mod (Copyright Dynare Team, GPL-3.0-or-later), with a shock to the limit.
var b c lb y m co bo yo;
varexo eu ev em;
parameters RHO BETA M R GAMMAC RHOM su sv sm;
R = 1.05; BETA = 0.93; RHO = 0.9; M = 1; GAMMAC = 2; RHOM = 0.7; su = 0.03; sv = 0.01; sm = 0.02;
model;
c = y + b - R*b(-1) + sv*ev;
[name='borrowing', relax='borrcon']
b = M*m*y;
[name='borrowing', bind='borrcon']
lb = 0;
lb = 1/c^GAMMAC - BETA*R/c(+1)^GAMMAC;
log(y) = RHO*log(y(-1)) + su*eu;
log(m) = RHOM*log(m(-1)) + sm*em;
co = 100*log(c/steady_state(c));
bo = 100*log(b/steady_state(b));
yo = 100*log(y);
end;
occbin_constraints;
name 'borrcon'; bind lb < 0; relax b > M*m*y;
end;
steady_state_model;
b = M; c = 1 + M - R*M; lb = (1 - BETA*R)/c^GAMMAC; y = 1; m = 1; co = 0; bo = 0; yo = 0;
end;
shocks; var eu = 1; var ev = 1; var em = 1; end;
steady; check;
varobs co bo yo;
estimated_params;
GAMMAC,,,,NORMAL_PDF,2,0.5; RHO,,,,BETA_PDF,0.8,0.1; RHOM,,,,BETA_PDF,0.7,0.1; M,,,,NORMAL_PDF,1,0.1;
su,,,,INV_GAMMA_PDF,0.03,0.03; sv,,,,INV_GAMMA_PDF,0.01,0.01; sm,,,,INV_GAMMA_PDF,0.02,0.02;
end;
stoch_simul(order=2, irf=0, nograph);
occbin_setup;
