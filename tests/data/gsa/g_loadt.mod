@#include "gnk.inc"
options_.TeX=1;
sensitivity(nodisplay,Nsam=128,pvalue_ks=0.05,pvalue_corr=0.05,alpha2_stab=0.2);
sensitivity(nodisplay,load_stab=1,redform=1,namendo=(y,r),namexo=(ea,er),namlagendo=(r,a),threshold_redform=[0.05 inf]);
