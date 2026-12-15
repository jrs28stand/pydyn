load cases.mat
n = {'a1','a2','a3','tri','dense','stack'};
R = struct();
for i=1:numel(n)
  [L, U] = ilu(eval(n{i}), struct('type','nofill'));
  R.([n{i} '_L']) = L; R.([n{i} '_U']) = U;
end
save('-mat7-binary','octave.mat','-struct','R');
