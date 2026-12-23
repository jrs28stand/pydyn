var x p r; varexo e u; parameters beta kappa sigma phi rr;
beta=0.99; kappa=0.1; sigma=1; phi=1.5; rr=0.5;
model; x=x(+1)-sigma*(r-p(+1))+e; p=beta*p(+1)+kappa*x+u; r=rr*r(-1)+(1-rr)*phi*p; end;
initval; x=0; p=0; r=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.2; end;
steady;
M2=M_; o2=options_; M2.params(4)=0.5; o2.noprint=true; oo2=oo_;
[e1,r1,i1]=check(M2,o2,oo2); s=sort(abs(e1)); oo_.z1=[s(1:2)' r1 i1(1) M_.params(4)]; oo_.z3=numel(i1); oo_.z4=double(isfield(oo_.dr,'eigval'));
o2.qz_criterium=0.3; [e1,r1,i1]=check(M_,o2,oo_); oo_.z2=[r1 i1(:)'];
