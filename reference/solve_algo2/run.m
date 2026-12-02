addpath('/home/claude/dl/src72/matlab/optimization');
addpath('/home/claude/dl/src72/matlab');
addpath('/home/claude/dl/src72/matlab/utilities/general');
global options_
options_.jacobian_flag = true; options_.solve_randomize_initial_guess = false; options_.gstep=[1e-2 1]; options_.verbosity=0; options_.debug=false;
options_.trust_region_initial_step_bound_factor = 1;
out = struct();
cases = {[1;1;1;1;1], [3;-1;2;0.5;1.5], [0.3;0.2;0.1;0.2;5]};
maxits = {50, 50, 3};
for algo = [2 4]
  options_.solve_algo = algo;
  for c = 1:numel(cases)
    [x, ef, fvec, fjac, ec] = dynare_solve(@blk, cases{c}, maxits{c}, 1e-10, 1e-10, options_);
    out.(sprintf('a%d_c%d_x',algo,c)) = x; out.(sprintf('a%d_c%d_ef',algo,c)) = ef; out.(sprintf('a%d_c%d_ec',algo,c)) = ec;
    out.(sprintf('a%d_c%d_f',algo,c)) = fvec;
  end
end
save('-mat7-binary','solve2_ref.mat','-struct','out');
