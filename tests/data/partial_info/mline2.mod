var pi r y g; varexo e u; parameters b k s fp fy; b=0.99;k=0.1;s=1;fp=1.5;fy=0.1;
model(linear); y=y(+1)-(r-pi(+1))/s+g; pi=b*pi(+1)+k*y+u; r=fp*pi+fy*y; g=0.8*g(-1)+e; end;
shocks; var e; stderr 1; var u; stderr 0.5; end;
varobs pi r;
steady;
oo_.dr.ys=oo_.steady_state;
[dr,info]=PCL_resol(M_, options_, oo_);
oo_.keep=dr;
