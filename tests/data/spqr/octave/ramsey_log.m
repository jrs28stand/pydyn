global SPQRLOG; SPQRLOG = {};
try, dynare ramsey_ex_aux noclearall nograph; catch e, disp(e.message); end
L = SPQRLOG; save('-v7','log.mat','L');
printf('%d calls\n', numel(L));
