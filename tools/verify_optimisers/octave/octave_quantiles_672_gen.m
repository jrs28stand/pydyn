pkg load statistics
rand('state',7);
P = [1e-10, 1-1e-10, 1e-6, 0.025, 0.5, 0.975, 0.3, 1e-3];
A = [0.3 0.5 0.9 1 1.7 2 2.5 3.5 5 8 12 20 35 0.05];
out = [];
for p = P
  for a = A
    for b = [0.7 1 2.2 3.5 9 25]
      out(end+1,:) = [p a b betainv(p,a,b) gaminv(p,a,b) norminv(p,a,b) wblinv(p,a,b) gammaincinv(p,a) betainc(p,a,b) gammainc(p*a*3,a)];
    end
  end
end
save('-v7','q.mat','out');
