function varargout = objective(varargin)
% Recording wrapper (pydyn verification, not part of Dynare): logs (x, loss) of every call of osr.objective to $CHK_LOG and
% calls the unmodified routine (a copy named objective_orig.m).
nout = max(nargout, 1);
[varargout{1:nout}] = osr.objective_orig(varargin{:});
x = varargin{1}(:);
fid = fopen(getenv('CHK_LOG'), 'a');
fwrite(fid, [numel(x); x; double(varargout{1})], 'double');
fclose(fid);
end
