var pi r y g; varexo e u; parameters b k s fp fy; b=0.99;k=0.1;s=1;fp=1.5;fy=0.1;
model(linear); y=y(+1)-(r-pi(+1))/s+g; pi=b*pi(+1)+k*y+u; r=fp*pi+fy*y; g=0.8*g(-1)+e; end;
shocks; var e; stderr 1; var u; stderr 0.5; end;
varobs pi r;
options_.partial_information=true;options_.order=1;options_.irf=5;options_.nograph=true;
[info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, {'pi','r'});
zz=options_.partial_information; oo_.zz=zz;
