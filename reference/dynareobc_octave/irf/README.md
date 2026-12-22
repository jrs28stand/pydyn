# DynareOBC reference output for the IRFs and moments (tests/test_obc_irf.py)

A two-constraint New Keynesian model (lower bound on the rate, floor on `s`) with smoothing on the BOUNDED rate (so that past
news shocks feed the state) and correlated shocks: `nks_o<order>.mod` in DynareOBC's form, `nks_occ.mod` in OccBin's.
DynareOBC set up as in ../README.md, plus, in `shimirf/` (patches, applied to copies put first on the path by
`obc_octave_irf.m`):

- `SlowIRFs.m` keeps the shock draws (burn-in included) so that pydyn can be fed the same;
- `DispMoments.m` keeps the `oo` it fills (DynareOBC's caller discards it; `momref.m` then calls it on the saved runs);
- `ObtainRootConditionalCovariance.m` uses `eig` (Octave's complex `schur` returned a complex root on this model and the
  integer programme refused it).

Commands, in a directory holding these files: `GLIBC_TUNABLES=glibc.rtld.execstack=2 octave --no-gui --quiet`, then

    run_irf('nks_o1.mod','o1_fast');                                run_irf('nks_o2.mod','o2_fast');
    run_irf('nks_o2.mod','o2_fast_scale3','ShockScale=3');
    run_irf('nks_o1.mod','o1_slow','SlowIRFs');                     run_irf('nks_o2.mod','o2_slow','SlowIRFs','ShockScale=2');
    run_irf('nks_o2.mod','o2_median','MedianIRFs');
    run_irf('nks_o1.mod','o1_cub','Cubature','QuasiMonteCarloLevel=6');
    run_irf('nks_o2.mod','o2_cub','Cubature','QuasiMonteCarloLevel=6');
    run_irf('nks_o2r4.mod','o2_slowcub','SlowIRFs','Cubature','QuasiMonteCarloLevel=6');
    momref
    % Sobol points of the cubature runs: sob = SobolSequence(size(Rcc,2), 127), saved as sob_irf_<tag>.mat

`CubatureRegions=4` stops with "Impossible problem encountered" on this model (not reproduced by pydyn, cause not
investigated). `SlowIRFs Cubature replic=8` did too until DynareOBC was given `../shims/lcp.m` (add that directory to
the path in `obc_octave_irf.m`, before `shimirf`).

**Order 3 and `FirstOrderAround...` runs** (made with that solver on the path and the `k_order` MEX of ../README.md;
`nks_o3.mod` = `nks_o2.mod` with `order=3`, `nks_o3r4.mod` = `nks_o2r4.mod` likewise; `one_o2.mod` / `one_o3.mod` are
the one-constraint model `../nks_max.mod` with these IRF settings, OccBin form `../nks_occ.mod`; `S =
'ShockSequenceFile=../shocks.mat'`):

    run_irf('nks_o3.mod','o3_fast');                                run_irf('nks_o3.mod','o3_slow','SlowIRFs','ShockScale=2');
    run_irf('nks_o3.mod','o3_median','MedianIRFs');                 run_irf('nks_o3.mod','o3_cub','Cubature','QuasiMonteCarloLevel=6');
    run_irf('nks_o3r4.mod','o3_slowcub','SlowIRFs','Cubature','QuasiMonteCarloLevel=6');
    run_irf('nks_o2.mod','o2_slowcub8','SlowIRFs','Cubature','QuasiMonteCarloLevel=6');
    run_irf('one_o3.mod','one_o3_fast',S);                          run_irf('one_o3.mod','one_o3_slow','SlowIRFs','ShockScale=2',S);
    run_irf('nks_o2.mod','o2_rss_fast','FirstOrderAroundRSS');
    run_irf('nks_o2.mod','o2_mean_slow','FirstOrderAroundMean','SlowIRFs','ShockScale=2');
    run_irf('nks_o3.mod','o3_rss_slow','FirstOrderAroundRSS','SlowIRFs','ShockScale=2');
    run_irf('nks_o2.mod','o2_mean_cub','FirstOrderAroundMean','Cubature','QuasiMonteCarloLevel=6');
