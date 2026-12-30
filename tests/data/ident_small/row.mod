var y x; varexo e; parameters rho c; rho=0.5; c=0.2;
model; y=(rho+c)*y(-1)+e; x=3; end;
shocks; var e; stderr 1; end;
estimated_params; rho, 0.5, 0.1, 0.9, normal_pdf, 0.5, 0.01; c, 0.2, normal_pdf, 0.2, 0.05; end;
varobs y;
identification(prior_mc=4);
