@#include "fs2000.common.inc"

estimation(mode_compute=6, silent_optimizer, order=1, datafile='fsdat_simul', nobs=192, mh_replic=0,
    optim=('NumberOfMh', 2, 'ncov-mh', 300, 'nscale-mh', 600, 'nclimb-mh', 20));
