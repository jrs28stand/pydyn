function run_irf(modfile, tag, varargin)
% One DynareOBC run, keeping what the pydyn tests compare: IRFs, their offsets, the IRFs without the bounds, the draws
% of SlowIRFs (burn-in included), the simulation and its moments.
  global oo_ dynareOBC_ M_ ALLSHOCKS
  ALLSHOCKS = [];
  tic; obc_octave_irf( modfile, 'ShockSequenceFile=shocks2.mat', 'SkipQuickPCheck', varargin{:} ); t = toc;
  r = struct( 'endo', oo_.endo_simul, 'ys', oo_.dr.ys, 'names', {cellstr(M_.endo_names)}, 'time', t, 'drop', dynareOBC_.SimulationDrop, ...
              'replic', dynareOBC_.Replications, 'shockscale', dynareOBC_.ShockScale );
  if isfield( oo_, 'irfs' ), r.irfs = oo_.irfs; r.offsets = dynareOBC_.IRFOffsets; r.irfs_nobound = dynareOBC_.IRFsWithoutBounds; end
  if ~isempty( ALLSHOCKS ), r.allshocks = ALLSHOCKS; end
  if isfield( oo_, 'mean' ), r.mean = oo_.mean; r.var = oo_.var; r.autocorr = oo_.autocorr; end
  if isfield( dynareOBC_, 'RootConditionalCovariance' ), r.Rcc = dynareOBC_.RootConditionalCovariance; end
  save( '-mat7-binary', sprintf( 'irf_%s.mat', tag ), '-struct', 'r' );
  printf( 'OBC %s COMPLETED in %.1f s\n', tag, t );
end
