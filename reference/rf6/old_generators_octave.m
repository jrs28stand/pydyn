fid=fopen('ref.txt','w');
seeds=[1 0 7 12345 -3.5 1e10 0.5 2^40+3];
for s=seeds
  randn('seed',s); x=randn(200,1); fprintf(fid,'N %.17g %s\n',s,sprintf('%.17g ',x));
  rand('seed',s); y=rand(50,1); fprintf(fid,'U %.17g %s\n',s,sprintf('%.17g ',y));
  fprintf(fid,'Q %.17g %.17g\n',rand('seed'),randn('seed'));
end
randn('seed',3); x=randn(20000,1); fprintf(fid,'L %.17g %.17g %.17g\n',sum(x),x(end),max(abs(x)));
randn('seed',5); a=randn(3,1); randn('state',2); b=randn(3,1); rand('state',1); c=rand(2,1);
randn('seed',5); a2=randn(3,1);
fprintf(fid,'I %s\n',sprintf('%.17g ',[a;b;c;a2]));
randn('state',1); d=randn(2,1); rand('seed',9); e=rand(2,1); f=randn(2,1);
fprintf(fid,'J %s\n',sprintf('%.17g ',[d;e;f]));
