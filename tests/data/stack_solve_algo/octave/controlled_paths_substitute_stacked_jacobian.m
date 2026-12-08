function A = controlled_paths_substitute_stacked_jacobian(A, y, y0, yT, exogenousvariables, steadystate, controlled_paths_by_period, M_)
global CPLOG
A = controlled_paths_substitute_stacked_jacobian_orig(A, y, y0, yT, exogenousvariables, steadystate, controlled_paths_by_period, M_);
if ~isempty(CPLOG)
    [i,j,v] = find(A);
    fid = fopen(CPLOG, 'ab');
    fwrite(fid, [size(A,1); numel(v); i(:); j(:); v(:)], 'double');
    fclose(fid);
end
end
