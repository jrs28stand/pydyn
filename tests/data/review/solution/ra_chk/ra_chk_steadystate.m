function [ys,params,check]=ra_chk_steadystate(ys,exo,M_,options_)
params=M_.params; check=0;
aa=params(1); alph=params(2); delt=params(3);
k=ys(2); c=aa*k^alph-delt*k; ys(3)=1; ys(1)=c;
if c<0; check=1; end
