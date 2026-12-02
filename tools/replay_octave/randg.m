function r = randg(varargin)
% Recording shadow of Octave's randg (reference generation only, see pydyn_record_call.m): returns the builtin's numbers unchanged.
r = builtin('randg', varargin{:});
pydyn_record_call('randg', varargin, r);
end
