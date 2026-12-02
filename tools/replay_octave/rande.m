function r = rande(varargin)
% Recording shadow of Octave's rande (reference generation only, see pydyn_record_call.m): returns the builtin's numbers unchanged.
r = builtin('rande', varargin{:});
pydyn_record_call('rande', varargin, r);
end
