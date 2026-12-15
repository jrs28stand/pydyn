load cases.mat
n = fieldnames(load('cases.mat'));
R = struct();
for i=1:numel(n)
  if n{i}(1)=='_', continue; end
  R.(n{i}) = pinv(eval(n{i}));
end
save('-mat7-binary','octave.mat','-struct','R');
