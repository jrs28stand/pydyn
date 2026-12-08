rand('seed',1); randn('seed',1);
cases = {};
cases{end+1} = NaN(3);
cases{end+1} = Inf(3);
cases{end+1} = -Inf(3);
cases{end+1} = [1 NaN; 2 3];
cases{end+1} = [1 Inf; 2 3];
cases{end+1} = [1 2; Inf 3];
cases{end+1} = [Inf 2; 3 4];
cases{end+1} = [NaN 2; 3 4];
cases{end+1} = [2 1 0; 1 2 NaN; 0 NaN 2];
cases{end+1} = [2 1 0; 1 2 Inf; 0 Inf 2];
cases{end+1} = [Inf 0; 0 Inf];
cases{end+1} = [NaN 0; 0 1];
cases{end+1} = [1 0; 0 NaN];
cases{end+1} = [1 0; 0 Inf];
cases{end+1} = [1 NaN 0; 0 1 0; 0 0 1];        % upper/lower triangular-ish
cases{end+1} = [1 0 0; 2 1 0; Inf 1 1];        % lower triangular with Inf
cases{end+1} = [1 2 3; 0 NaN 4; 0 0 5];        % upper triangular with NaN
cases{end+1} = [1 2 3; 0 Inf 4; 0 0 5];
cases{end+1} = NaN; cases{end+1} = Inf; cases{end+1} = -Inf; cases{end+1} = 0; cases{end+1} = 2;
A = randn(5); A(2,3)=NaN; cases{end+1}=A;
A = randn(5); A(2,3)=Inf; cases{end+1}=A;
A = randn(5); A=A*A'; A(1,2)=NaN; A(2,1)=NaN; cases{end+1}=A;
A = randn(5); A=A*A'; A(1,1)=Inf; cases{end+1}=A;
A = randn(5); A(:,2)=Inf; cases{end+1}=A;
A = randn(5); A(3,:)=NaN; cases{end+1}=A;
A = randn(4); A(1,1)=Inf; A(2,2)=-Inf; cases{end+1}=A;
A = zeros(3); cases{end+1}=A;
A = [1 2; 2 4]; cases{end+1}=A;
A = [1 2; 2 4]*1e-200; cases{end+1}=A;
X = cell(size(cases)); W = cell(size(cases)); RC = cell(size(cases));
for k=1:numel(cases)
  lastwarn('');
  try
    [x, rc] = inv(cases{k}); 
  catch err
    x = err.message; rc = NaN;
  end
  X{k}=x; RC{k}=rc; W{k}=lastwarn();
end
save('-v7','out.mat','cases','X','W','RC');
for k=1:numel(cases), printf('%d: %s | rc=%g | all-nan=%d all-inf=%d\n',k,W{k},RC{k}, isnumeric(X{k}) && all(isnan(X{k})(:)), isnumeric(X{k}) && all(isinf(X{k})(:))); end
