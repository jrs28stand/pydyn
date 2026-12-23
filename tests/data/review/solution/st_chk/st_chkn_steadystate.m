function [ys,params,check]=st_chkn_steadystate(ys,exo,M_,options_)
params=M_.params; check=0; ys(1)=params(1); ys(2)=2*params(1);
if params(1)>0.5; check=1; params(1)=9; end
