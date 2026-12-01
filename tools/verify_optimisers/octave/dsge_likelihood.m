function varargout = dsge_likelihood(varargin)
% Recording wrapper (pydyn verification, not part of Dynare): logs every (x, fval) the optimiser receives to $CHK_LOG
% and calls the unmodified Dynare 7.2 routine (a copy named dsge_likelihood_orig.m).
% If $CHK_NOISE is set, fval is multiplied by 1 + amp*u(x), u a deterministic pseudo-random number in [-1, 1] that depends on
% x and $CHK_SEED only (it does not touch Octave's random streams), to measure the optimiser's sensitivity to rounding noise.
persistent done_eval
if isempty(done_eval) && ~isempty(getenv('CHK_PHASE'))        % first call made by the optimiser (chk_dump_state sets CHK_PHASE)
    done_eval = true;
    pts = getenv('CHK_EVAL');            % evaluate the points of a file (n, k, then k points of n doubles) with Dynare's routine
    if ~isempty(pts)
        fid = fopen(pts, 'r'); hdr = fread(fid, 2, 'double'); P = fread(fid, [hdr(1), hdr(2)], 'double'); fclose(fid);
        R = zeros(4, hdr(2));
        fid2 = fopen([pts '.dr'], 'w');       % per point: steady state, eigenvalues (re, im), ghx, ghu of the solution
        for j = 1:hdr(2)
            try
                [fv, inf_, ef, ~, ~, ss_, ~, ~, dr_] = dsge_likelihood_orig(P(:, j), varargin{2:end});
                ev_ = dr_.eigval(:);
                for v_ = {ss_(:), real(ev_), imag(ev_), dr_.ghx(:), dr_.ghu(:)}, fwrite(fid2, [numel(v_{1}); v_{1}], 'double'); end
                R(:, j) = [fv; inf_(1); numel(inf_); ef];
            catch err
                R(:, j) = [NaN; -999; 0; 0];
            end
        end
        fclose(fid2);
        fid = fopen([pts '.out'], 'w'); fwrite(fid, R, 'double'); fclose(fid);
        error('CHK_EVAL: done');
    end
end
nout = max(nargout, 1);
[varargout{1:nout}] = dsge_likelihood_orig(varargin{:});
x = varargin{1}(:);
amp = str2double(getenv('CHK_NOISE'));
if ~isnan(amp) && amp ~= 0 && isfinite(varargout{1})
    seed = str2double(getenv('CHK_SEED'));
    s = sum(x .* (1:numel(x))' .* [1.4142135623731; 1.7320508075689; 2.2360679774998; 2.6457513110646; 3.3166247903554; 3.6055512754640](1:numel(x)));
    h = sin(s * 1e7 + 12.9898 * (seed + 1)) * 43758.5453;
    u = 2 * (h - floor(h)) - 1;
    varargout{1} = varargout{1} * (1 + amp * u);
end
fid = fopen(getenv('CHK_LOG'), 'a');
fwrite(fid, [numel(x); x; double(varargout{1})], 'double');
fclose(fid);
if numel(varargout) >= 4 && isnumeric(varargout{4}) && numel(varargout{4}) > numel(x) && ~isempty(getenv('CHK_LIK'))   % per-period contributions (newrat's outer product gradient)
    fid = fopen([getenv('CHK_LOG') '.lik'], 'a');
    fwrite(fid, [numel(x); x; numel(varargout{4}); double(varargout{4}(:))], 'double');
    fclose(fid);
end
if numel(varargout) >= 4 && isnumeric(varargout{4}) && numel(varargout{4}) == numel(x)    % analytic_derivation: the score of the call
    fid = fopen([getenv('CHK_LOG') '.grad'], 'a');
    fwrite(fid, [numel(x); x; double(varargout{4}(:))], 'double');
    fclose(fid);
end
end
