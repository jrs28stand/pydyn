% Runs every case of cases.mat under Octave 8.4: [x, flag, relres, iter, resvec] and the text printed with one output.
1;
load cases.mat
R = {};
for k = 1:ncases
    c = eval(sprintf('case_%d', k));
    args = {};
    if strcmp(c.solver, 'gmres')
        a = {c.A, c.b, [], [], [], [], [], []};
        if isfield(c, 'restart') && ~isempty(c.restart), a{3} = c.restart; end
        if isfield(c, 'tol') && ~isempty(c.tol), a{4} = c.tol; end
        if isfield(c, 'maxit') && ~isempty(c.maxit), a{5} = c.maxit; end
        if isfield(c, 'M1') && ~isempty(c.M1), a{6} = c.M1; end
        if isfield(c, 'M2') && ~isempty(c.M2), a{7} = c.M2; end
        if isfield(c, 'x0') && ~isempty(c.x0), a{8} = c.x0(:); end
        f = @gmres;
    else
        a = {c.A, c.b, [], [], [], [], []};
        if isfield(c, 'tol') && ~isempty(c.tol), a{3} = c.tol; end
        if isfield(c, 'maxit') && ~isempty(c.maxit), a{4} = c.maxit; end
        if isfield(c, 'M1') && ~isempty(c.M1), a{5} = c.M1; end
        if isfield(c, 'M2') && ~isempty(c.M2), a{6} = c.M2; end
        if isfield(c, 'x0') && ~isempty(c.x0), a{7} = c.x0(:); end
        f = @bicgstab;
    end
    r = struct('name', c.name);
    try
        [x, fl, rr, it, rv] = f(a{:});
        r.x = x; r.flag = fl; r.relres = rr; r.iter = it; r.resvec = rv;
        r.text = evalc('f(a{:});');
    catch err
        r.error = err.message;
    end
    R{k} = r;
end
results = R;
save('-mat7-binary', 'octave_results.mat', 'results');
