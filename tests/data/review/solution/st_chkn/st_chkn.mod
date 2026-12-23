var y z; varexo e; parameters a; a=0.2;
model; y=a+0*y(-1)+e; z=2*y+0.1*(z(+1)-2*a); end;
steady; oo_.k1=oo_.steady_state; options_.noprint=false;
a=0.7;
steady; oo_.k2=oo_.steady_state;
