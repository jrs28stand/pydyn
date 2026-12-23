var x p r; varexo e u; parameters beta kappa sigma phi rr;
beta=0.99; kappa=0.1; sigma=1; phi=1.5; rr=0.5;
model; x=x(+1)-sigma*(r-p(+1))+e; p=beta*p(+1)+kappa*x+u; r=rr*r(-1)+(1-rr)*phi*p; end;
initval; x=0; p=0; r=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.2; end;
steady;
phis=[1.5 0.5 1.2 0.9]; out=zeros(4,3); ev=zeros(4,1);
for i=1:4; set_param_value('phi',phis(i)); [e1,r1,i1]=check(M_,options_,oo_); out(i,:)=[phis(i) r1 i1(1)]; s=sort(abs(e1)); ev(i)=s(2); end;
oo_.z1=out; oo_.z2=ev;
