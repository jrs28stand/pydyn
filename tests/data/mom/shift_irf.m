function [y, e] = shift_irf(irfs, M_, options_mom_, ys_)
e = 0; y = irfs;
j = find(strcmp('n', M_.endo_names)); g = M_.params(strcmp('gam', M_.param_names));
y(2:end, j, :) = irfs(1:end-1, j, :); y(1, j, :) = 0;
y(:, j, :) = 100*y(:, j, :)/ys_(j)/g;
