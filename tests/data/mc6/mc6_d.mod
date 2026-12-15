@#include "fs2000.common.inc"

estimation(mode_compute=6, silent_optimizer, order=1, datafile='fsdat_simul', nobs=192, mh_replic=0,
    optim=('NumberOfMh', 3, 'ncov-mh', 100, 'nscale-mh', 1500, 'nclimb-mh', 100, 'InitialCovarianceMatrix', 'prior',
           'AcceptanceRateTarget', 0.44));
