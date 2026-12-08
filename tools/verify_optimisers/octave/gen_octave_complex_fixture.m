fid=fopen('in.bin'); X=fread(fid,[5 Inf],'double')'; fclose(fid);
N=size(X,1); R=zeros(N,24);
for i=1:N
  a=X(i,1); b=X(i,2); c=X(i,3); d=X(i,4); e=X(i,5);
  z1 = a^b;            % complex from real
  z2 = z1*(c+0) ;      % complex*real
  w = complex(c,d); w = w*1; % complex (c,d)
  z3 = z1*w; z4 = z1/w; z5 = c/z1; z6 = z1^3; z7 = z1^(-2); z8 = z1^c; z9 = c^w; z10 = log(z1); z11 = exp(z1); z12 = abs(z1);
  rr = [z1 z2 z3 z4 z5 z6 z7 z8 z9 z10 z11 z12];
  R(i,:) = [real(rr) imag(rr)];
end
fid=fopen('out.bin','w'); fwrite(fid,R','double'); fclose(fid);
