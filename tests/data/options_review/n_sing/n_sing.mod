var y z; varexo e; parameters r; r=0.5;
model; y=r*y(-1)+0.2*y(+1)^2+z+e; y+z=r*y(-1)+0.2*y(+1)^2+z+e+z; end;
steady_state_model; y=0; z=0; end;
shocks(learnt_in=1); var e; periods 1; values 0.2; end;
perfect_foresight_with_expectation_errors_setup(periods=5);
perfect_foresight_with_expectation_errors_solver(check_jacobian_singularity);
