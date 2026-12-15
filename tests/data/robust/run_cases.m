% Octave 8.4: A\b with its warning, and sim1.m's lin_solve_robust (the function is copied from Dynare 7.2's sim1.m) for each case.
1;
function disp_verbose(varargin)
end
function [x, flag, relres] = lin_solve_robust(A, b, options_)
if norm(b) < sqrt(eps) % then x = 0 is a solution
    x = 0; flag = 0; relres = 0;
    return
end
x = A\b;
if ~options_.simul.allow_nonfinite_values
    x(~isfinite(x)) = 0;
end
[ x, flag, relres ] = bicgstab(A, b, [], [], [], [], x);
if flag == 0
    return
end
old_x = x;
old_relres = relres;
[ x, flag, relres ] = bicgstab(A, b);
if flag == 0
    return
end
if ~options_.simul.allow_nonfinite_values
    x(~isfinite(x)) = 0;
end
if old_relres < relres
    x = old_x;
end
[ x, flag, relres ] = gmres(A, b, [], [], [], [], [], x);
if flag == 0
    return
end
if ~options_.simul.allow_nonfinite_values
    x(~isfinite(x)) = 0;
end
old_x = x;
old_relres = relres;
[ x, flag, relres ] = gmres(A, b);
if flag == 0
    return
end
if ~options_.simul.allow_nonfinite_values
    x(~isfinite(x)) = 0;
end
if old_relres < relres
    x = old_x;
    relres = old_relres;
end
old_x = x;
old_relres = relres;
x = pinv(full(A)) * b;
if ~options_.simul.allow_nonfinite_values
    x(~isfinite(x)) = 0;
end
relres = norm(b - A*x) / norm(b);
if old_relres < relres
    x = old_x;
    relres = old_relres;
end
flag = (relres > 1e-6);
end
load cases.mat
R = {};
for k = 1:ncases
    c = eval(sprintf('c%d', k));
    r = struct('name', c.name);
    lastwarn('');
    x = c.A \ c.b;
    r.bs = x; [m, id] = lastwarn(); r.bs_warn = id;
    lastwarn('');
    warning('off', 'Octave:singular-matrix');
    warning('off', 'Octave:nearly-singular-matrix');
    opt.simul.allow_nonfinite_values = false;
    [x, fl, rr] = lin_solve_robust(c.A, c.b, opt);
    r.rob = x; r.rob_flag = fl; r.rob_relres = rr;
    opt.simul.allow_nonfinite_values = true;
    [x, fl, rr] = lin_solve_robust(c.A, c.b, opt);
    r.robnf = x; r.robnf_flag = fl;
    warning('on', 'Octave:singular-matrix');
    warning('on', 'Octave:nearly-singular-matrix');
    R{k} = r;
end
results = R;
save('-mat7-binary', 'octave_results.mat', 'results');
