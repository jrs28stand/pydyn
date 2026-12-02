function varargout = objective(varargin)
% Recording wrapper (pydyn verification, not part of Dynare): logs (x, loss) of every call of osr.objective to $CHK_LOG and
% calls the unmodified routine (a copy named objective_orig.m).
nout = max(nargout, 1);
[varargout{1:nout}] = osr.objective_orig(varargin{:});
x = varargin{1}(:);
if nargout >= 4 && ~isempty(varargout{4})          % analytic gradient: the same calls, in a second file (n, x, gradient)
    fg = fopen([getenv('CHK_LOG') '.grad'], 'a');
    fwrite(fg, [numel(x); x; varargout{4}(:)], 'double');
    fclose(fg);
end
fid = fopen(getenv('CHK_LOG'), 'a');
fwrite(fid, [numel(x); x; double(varargout{1})], 'double');
fclose(fid);
end
