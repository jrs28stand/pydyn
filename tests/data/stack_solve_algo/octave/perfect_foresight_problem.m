function varargout = perfect_foresight_problem(varargin)
% shadow: logs every call (x, residuals, Jacobian triplets) to the file PFLOG; the original is the MEX file copy
global PFLOG
[varargout{1:max(nargout,1)}] = perfect_foresight_problem_orig(varargin{:});
if ~isempty(PFLOG)
    x = varargin{1}; r = varargout{1};
    fid = fopen(PFLOG, 'ab');
    fwrite(fid, [numel(x); x(:); numel(r); r(:)], 'double');
    if nargout == 2
        [i,j,v] = find(varargout{2});
        fwrite(fid, [1; size(varargout{2},1); numel(v); i(:); j(:); v(:)], 'double');
    else
        fwrite(fid, 0, 'double');
    end
    fclose(fid);
end
end
