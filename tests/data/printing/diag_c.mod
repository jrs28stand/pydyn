var x y w u; varexo e;
model;
x = 0.5*x(-1) + y + e;
2*x = x(-1) + 2*y + 2*e;
w(+1) = u(-1);
u = 0.3*u(-1)+e;
end;
model_diagnostics;
