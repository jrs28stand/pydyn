var pi r y g; varexo e u; parameters b k s fp fy; b=0.99;k=0.1;s=1;fp=1.5;fy=0.1;
model(linear); y=y(+1)-(r-pi(+1))/s+g; pi=b*pi(+1)+k*y+u; g=0.8*g(-1)+e; end;
shocks; var e; stderr 1; var u; stderr 0.5; end;
planner_objective pi^2+0.5*y^2+0.1*r^2;
ramsey_model(planner_discount=0.99,instruments=(r));
varobs pi r;
stoch_simul(order=1,partial_information,nograph,irf=8,contemporaneous_correlation) pi y;
