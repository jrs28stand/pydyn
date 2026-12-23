var y x w; varexo e u; model; y=0.5*y(-1)+0.3*x+e; x=0.7*x(-1)+u; w=y+x; end;
initval; y=0;x=0;w=0; end;
histval; y(0)=0.1; x(0)=0.2; end;
shocks; var e; stderr 0.1; var u; stderr 0.2; end;
bl=dseries([zeros(5,1) 0.1*ones(5,1)],2,{'u','e'});
[dev,base,irfs]=backward_model_irf([], bl, {'e'}, {'y','x'}, 5);
oo_.n=base.name; oo_.d=base.data;
