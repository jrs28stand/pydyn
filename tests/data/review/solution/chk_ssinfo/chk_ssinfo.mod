var y k; varexo e; parameters r m; r=0.5; m=2;
model; y=m*(1-r)+r*y(-1)+e; k^2=m-1+0*k(+1); end; initval; y=2; k=1; end;
steady;
options_.noprint=true; M2=M_; M2.params(2)=-3;
[ys,pp,info]=evaluate_steady_state(oo_.steady_state,oo_.exo_steady_state,M2,options_,true); oo_.z1=info(1);
z=0; try; check(M2,options_,oo_); catch; z=1; end; oo_.z2=z;
