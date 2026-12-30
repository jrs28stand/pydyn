// An and Schorfheide (2007), from Dynare's tests/estimation/method_of_moments/AnScho (adapted by Willi Mutschler, Copyright Dynare Team,
// GPL-3.0-or-later).  Changes: no shock correlation, shock standard deviations as parameters, and a bound on R that is never reached:
// pydyn's particle filter for models with a bound can then serve as the comparison.
var c p R Rs g y z INFL INT YGR;
varexo e_r e_g e_z;
parameters tau nu kap cyst psi1 psi2 rhor rhog rhoz rrst pist gamst sr sg sz;
tau = 2; nu = 0.1; kap = 0.33; cyst = 0.85; psi1 = 1.5; psi2 = 0.125; rhor = 0.75; rhog = 0.95; rhoz = 0.9;
rrst = 1; pist = 3.2; gamst = 0.55; sr = 0.2; sg = 0.8; sz = 0.45;
model;
#pist2 = exp(pist/400);
#rrst2 = exp(rrst/400);
#bet   = 1/rrst2;
#phi   = tau*(1-nu)/nu/kap/pist2^2;
#gst   = 1/cyst;
#cst   = (1-nu)^(1/tau);
#yst   = cst*gst;
#dy    = y-y(-1);
1 = exp(-tau*c(+1)+tau*c+R-z(+1)-p(+1));
(1-nu)/nu/phi/(pist2^2)*(exp(tau*c)-1) = (exp(p)-1)*((1-1/2/nu)*exp(p)+1/2/nu) - bet*(exp(p(+1))-1)*exp(-tau*c(+1)+tau*c+y(+1)-y+p(+1));
exp(c-y) = exp(-g) - phi*pist2^2*gst/2*(exp(p)-1)^2;
Rs = rhor*R(-1) + (1-rhor)*psi1*p + (1-rhor)*psi2*(dy+z) + sr*e_r/100;
[name='rule', relax='zlb']
R = Rs;
[name='rule', bind='zlb']
R = -10;
g = rhog*g(-1) + sg*e_g/100;
z = rhoz*z(-1) + sz*e_z/100;
YGR = gamst+100*(dy+z);
INFL = pist+400*p;
INT = pist+rrst+4*gamst+400*R;
end;
occbin_constraints;
name 'zlb'; bind Rs < -10; relax Rs > -10;
end;
steady_state_model;
z = 0; p = 0; g = 0; R = 0; Rs = 0; c = 0; y = 0; YGR = gamst; INFL = pist; INT = pist + rrst + 4*gamst;
end;
shocks; var e_r = 1; var e_g = 1; var e_z = 1; end;
steady; check;
varobs INT YGR INFL;
estimated_params;
tau,,,,GAMMA_PDF,2,0.5; kap,,,,GAMMA_PDF,0.33,0.1; psi1,,,,GAMMA_PDF,1.5,0.25; psi2,,,,GAMMA_PDF,0.125,0.1;
rhor,,,,BETA_PDF,0.5,0.2; rhog,,,,BETA_PDF,0.8,0.1; rhoz,,,,BETA_PDF,0.66,0.15;
rrst,,,,GAMMA_PDF,0.5,0.5; pist,,,,GAMMA_PDF,7,2; gamst,,,,NORMAL_PDF,0.4,0.2;
sr,,,,INV_GAMMA_PDF,0.5,0.26; sg,,,,INV_GAMMA_PDF,1.25,0.65; sz,,,,INV_GAMMA_PDF,0.63,0.33;
end;
stoch_simul(order=2, irf=0, nograph);
occbin_setup;
