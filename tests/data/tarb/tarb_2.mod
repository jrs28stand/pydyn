@#include "fs2000.common.inc"

estimation(order=1, datafile='fsdat_simul', nobs=192, loglinear, mode_compute=4, silent_optimizer, nograph,
    mh_replic=6, mh_nblocks=2, mh_jscale=0.5, posterior_sampling_method='tailored_random_block_metropolis_hastings',
    posterior_sampler_options=('mode_compute', 2, 'new_block_probability', 0.3, 'optim', ('MaxIter', 2, 'ns', 3, 'nt', 3, 'neps', 3)));
