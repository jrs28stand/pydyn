d=load('cases.mat'); n=numel(d.A); X=cell(1,n);
warning('off','all');
for k=1:n, A=d.A{k}; b=d.b{k}; X{k}=A\b; end
save('-v7','out.mat','X');
