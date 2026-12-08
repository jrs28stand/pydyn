function varargout = linear_perfect_foresight_problem(varargin)
global PFLOG PFNA
[varargout{1:max(nargout,1)}] = linear_perfect_foresight_problem_orig(varargin{:});
if ~isempty(PFLOG)
    x = varargin{1}; r = varargout{1};
    fid = fopen(PFLOG, 'ab');
    fwrite(fid, [numel(x); x(:); numel(r); r(:)], 'double');
    if nargout == 2 && PFNA == 0
        PFNA = 1;
        [i,j,v] = find(varargout{2});
        fwrite(fid, [1; size(varargout{2},1); numel(v); i(:); j(:); v(:)], 'double');
    elseif nargout == 2
        fwrite(fid, 2, 'double');
    else
        fwrite(fid, 0, 'double');
    end
    fclose(fid);
end
end
