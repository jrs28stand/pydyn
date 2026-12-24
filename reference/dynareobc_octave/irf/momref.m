% DynareOBC's own DispMoments on a saved DynareOBC simulation (its caller discards the oo it fills).
addpath( '/home/claude/ref/dynareOBC/Core/Utils' ); addpath( '/home/claude/work/obcoct/shims' ); addpath( '/home/claude/ref/d45/dynare-4.5.4/matlab' ); addpath( [ pwd '/shimirf' ] );
pkg load statistics
global DISPOO
for t = { 'o1_fast', 'o2_fast' }
  d = load( [ 'irf_' t{1} '.mat' ] );
  o = struct( 'hp_filter', 0, 'nomoments', 1, 'nocorr', 0, 'noprint', 1, 'ar', 5 );
  n = numel( d.names ) - 2; % without the two shadow variables DynareOBC adds
  D = struct( 'SimulationDrop', d.drop, 'VariableSelect', 1:n, 'MLVNames', {{}}, 'MLVSelect', [], 'EndoVariables', {d.names(1:n)'}, 'DynareVersion', 4.5 );
  DispMoments( [], o, struct( 'endo_simul', d.endo ), D );
  r = struct( 'mean', DISPOO.mean, 'var', DISPOO.var, 'autocorr', {DISPOO.autocorr}, 'names', {d.names(1:n)}, 'drop', d.drop );
  save( '-mat7-binary', [ 'mom_' t{1} '.mat' ], '-struct', 'r' );
end
disp(r.mean'); d.names
