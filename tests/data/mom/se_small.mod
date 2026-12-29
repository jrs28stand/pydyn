var c n iv k a b z;
varexo u v w;
parameters ALFA BETTA ETAc RHOA DELTA NSS RHOB RHOZ THETA;
ALFA=0.36; BETTA=0.984; ETAc=2; RHOA=0.95; DELTA=0.025; NSS=0.3333; RHOB=0.8; RHOZ=0.7;
@#ifndef DERIVED
THETA=30;
@#endif
model;
0 = -exp(c)^(-ETAc) + BETTA*exp(z)*exp(c(+1))^(-ETAc)*(ALFA*exp(a(+1))*exp(k)^(ALFA-1)*exp(n(+1))^(1-ALFA)+1-DELTA);
0 = -THETA*exp(b)*exp(n)^2*exp(c)^ETAc + (1-ALFA)*exp(a)*exp(k(-1))^ALFA*exp(n)^(1-ALFA);
0 = -exp(c)-exp(iv)+exp(a)*exp(k(-1))^ALFA*exp(n)^(1-ALFA);
0 = -exp(k)+(1-DELTA)*exp(k(-1))+exp(iv);
0 = -a+RHOA*a(-1)+u;
0 = -b+RHOB*b(-1)+v;
0 = -z+RHOZ*z(-1)+w;
end;
steady_state_model;
KN = ((1/BETTA-1+DELTA)/ALFA)^(1/(ALFA-1));
CN = KN^ALFA-DELTA*KN;
@#ifdef DERIVED
N = NSS;
THETA = (1-ALFA)*KN^ALFA/(N*(CN*N)^ETAc);
@#else
N = ((1-ALFA)*KN^ALFA/(THETA*CN^ETAc))^(1/(1+ETAc));
@#endif
c=log(CN*N); n=log(N); k=log(KN*N); iv=log(DELTA*KN*N); a=0; b=0; z=0;
end;
steady;
shocks; var u; stderr 0.0072; var v; stderr 0.01; var w; stderr 0.003; end;
varobs c n iv;
estimated_params;
ALFA,0.36; BETTA,0.984; ETAc,2; RHOA,0.95; RHOB,0.8; RHOZ,0.7; stderr u,0.0072; stderr v,0.01; stderr w,0.003;
end;
matched_moments;
c; n; iv; c*c; c*n; c*iv; n*n; n*iv; iv*iv; c*c(-1); n*n(-1); iv*iv(-1);
end;
method_of_moments(mom_method=GMM, datafile='se_small.mat', order=2, pruning, weighting_matrix=['DIAGONAL'], mode_compute=0, nograph, se_tolx=1e-5);
