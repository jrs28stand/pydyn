@#define shocks = true
@#include "lbj_controlled_paths_common.inc"

perfect_foresight_setup(periods=30, first_simulation_period = 2001Y);
perfect_foresight_solver(stack_solve_algo = 1);
yl=oo_.endo_simul; xl=oo_.exo_simul; itl=oo_.deterministic_simulation.iterations; errl=oo_.deterministic_simulation.error;
perfect_foresight_solver(stack_solve_algo = 0);
y0=oo_.endo_simul; x0=oo_.exo_simul;
