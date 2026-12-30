@#include "gnk.inc"
options_.TeX=1;
irf_calibration(relative_irf);
yobs(1:3), ea, [20, 180];
end;
sensitivity(nodisplay,Nsam=100,ilptau=0);
