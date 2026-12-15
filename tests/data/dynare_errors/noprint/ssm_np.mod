@#define NP = 1
var x;
varexo e;
parameters a;
a = 2;
model;
x = 0.5*x(-1) + a + e;
end;
steady_state_model;
x = 3;
end;
@#ifdef NP
options_.noprint = 1;
@#endif
steady;
