var x; varexo e; parameters rho; rho=0.5;
model(linear); x=rho*x(-1)+e; end;
shocks; var e; stderr 1; end;
stoch_simul(order=1, irf=0, noprint, nograph);
load F.txt;
oo_.r = F(1); oo_.F = F;
load G.dat
oo_.G = G;
H = load('F.txt'); oo_.H = H;
