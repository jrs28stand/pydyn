@#include "fs2000.common.inc"

estimation(mode_compute=6, silent_optimizer, order=1, datafile='fsdat_simul', nobs=192, mh_replic=0,
    optim=('NumberOfMh', 1, 'ncov-mh', 150, 'nscale-mh', 1000, 'nclimb-mh', 50));
