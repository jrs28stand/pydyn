@#include "fs2000.common.inc"

estimation(mode_compute=6, silent_optimizer, order=1, datafile='fsdat_simul', nobs=192, mh_replic=20, mh_nblocks=2, mh_drop=0.5,
    nograph, optim=('NumberOfMh', 1, 'ncov-mh', 100, 'nscale-mh', 500, 'nclimb-mh', 10));
