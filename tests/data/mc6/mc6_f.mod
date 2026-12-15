@#include "fs2000.common.inc"

estimation(mode_compute=6, silent_optimizer, order=1, datafile='fsdat_simul', nobs=192, mh_replic=0,
    optim=('NumberOfMh', 1, 'ncov-mh', 150, 'nscale-mh', 500, 'nclimb-mh', 10));

estimation(mode_compute=6, mode_file='mc6_f/Output/mc6_f_mode', silent_optimizer, order=1, datafile='fsdat_simul', nobs=192, mh_replic=0,
    optim=('NumberOfMh', 2, 'ncov-mh', 100, 'nscale-mh', 500, 'nclimb-mh', 20, 'InitialCovarianceMatrix', 'previous'));
