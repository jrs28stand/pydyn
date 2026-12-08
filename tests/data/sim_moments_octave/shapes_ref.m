d = load('Y.mat'); ar = 5; R = cell(1,numel(d.Y));
for q=1:numel(d.Y)
  y = d.Y{q}; m = mean(y); y = y - m;
  s2 = mean(y.*y); s = sqrt(s2);
  V = y'*y/size(y,1);
  sk = (mean(y.^3)./s2.^1.5)'; ku = (mean(y.^4)./(s2.*s2)-3)';
  corr = (y'*y/size(y,1))./(s'*s);
  out = {m', s', s2', sk, ku, V, corr};
  for i=1:ar
    out{end+1} = y(ar+1:end,:)'*y(ar+1-i:end-i,:)./((size(y,1)-ar)*std(y(ar+1:end,:))'*std(y(ar+1-i:end-i,:)));
  end
  R{q} = out;
end
save('-v7','R.mat','R');
