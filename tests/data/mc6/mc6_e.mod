@#include "fs2000.common.inc"

estimation(mode_compute=6, silent_optimizer, order=1, datafile='fsdat_simul', nobs=192, mh_replic=0,
    optim=('NumberOfMh', 2, 'ncov-mh', 200, 'nscale-mh', 500, 'nclimb-mh', 10));

estimation(order=1, silent_optimizer, datafile='fsdat_simul', nobs=192, loglinear, mode_compute=0, mode_file='mc6_e/Output/mc6_e_mode', mh_replic=10,
    posterior_sampler_options=('scale_file', 'mc6_e/Output/mc6_e_optimal_mh_scale_parameter'));
