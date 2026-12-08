% Octave 8.4 + statistics 1.6.3 values for tests/test_octave_specfun.py: gi_in.txt (x, a) and q_in.txt (p, k, theta, a, b),
% one scalar call per element as Dynare makes them; writes gi_out.bin and q_out.bin (column-major doubles).
pkg load statistics
G = load('gi_in.txt'); n = rows(G); R = zeros(n, 2);
for i = 1:n
  R(i,1) = gammainc(G(i,1), G(i,2)); R(i,2) = gammainc(G(i,1), G(i,2), 'upper');
end
fid = fopen('gi_out.bin','w'); fwrite(fid, R, 'double'); fclose(fid);
Q = load('q_in.txt'); n = rows(Q); R = zeros(n, 7);
for i = 1:n
  p = Q(i,1);
  R(i,1) = gammaincinv(p, Q(i,2)); R(i,2) = gaminv(p, Q(i,2), Q(i,3)); R(i,3) = betainv(p, Q(i,4), Q(i,5));
  R(i,4) = norminv(p, Q(i,3), Q(i,2)); R(i,5) = wblinv(p, Q(i,3), Q(i,4)); R(i,6) = betacdf(p, Q(i,4), Q(i,5)); R(i,7) = betapdf(p, Q(i,4), Q(i,5));
end
fid = fopen('q_out.bin','w'); fwrite(fid, R, 'double'); fclose(fid);
