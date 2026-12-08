d = load('cases2.mat'); cs = d.cases; X = cell(size(cs)); W = cell(size(cs));
for k=1:numel(cs)
  lastwarn(''); x = inv(cs{k}); X{k} = x; W{k} = lastwarn();
end
save('-v7','o2.mat','X','W');
