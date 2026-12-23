var c k; varexo x; parameters alph delt bet aa;
alph=.5; delt=.02; bet=.05; aa=.5;
model;
c+k=aa*x*k(-1)^alph+(1-delt)*k(-1);
1/c=(1/(1+bet))*(aa*alph*x(+1)*k^(alph-1)+1-delt)/c(+1);
end;
initval; x=1; k=12; c=1.5; end;
steady;
v=[1.1 0.9 1.2];
for i=1:3
shocks(overwrite); var x; periods 1:2; values (v(i)); end;
perfect_foresight_setup(periods=20);
perfect_foresight_solver;
oo_.all(:,:,i)=oo_.endo_simul;
end
