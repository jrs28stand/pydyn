@#include "fs2000.common.inc"

estimation(mode_compute=6, silent_optimizer, order=1, datafile='fsdat_simul', nobs=192, mh_replic=0,
    optim=('NumberOfMh', 2, 'ncov-mh', 200, 'nscale-mh', 500, 'nclimb-mh', 0, 'InitialCovarianceMatrix', 'identity',
           'AcceptanceRateTarget', 0.25));
