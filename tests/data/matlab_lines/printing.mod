@#include "base.inc"
disp('@@START');
v = nanmean([1 NaN 3]);
fprintf('0:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([1;NaN;3]);
fprintf('1:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([1 2 NaN;4 NaN 6]);
fprintf('2:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([1 2 NaN;4 NaN 6],1);
fprintf('3:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([1 2 NaN;4 NaN 6],2);
fprintf('4:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([1 2 NaN;4 NaN 6],3);
fprintf('5:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([NaN 1;NaN 2]);
fprintf('6:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean(5);
fprintf('7:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean(NaN);
fprintf('8:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([]);
fprintf('9:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([NaN NaN NaN]);
fprintf('10:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([1 NaN 3],2);
fprintf('11:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([1;NaN;3],2);
fprintf('12:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean(zeros(0,3));
fprintf('13:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean(zeros(3,0));
fprintf('14:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmean([0.1 0.2 0.3;0.4 NaN 0.6;0.7 0.8 0.9]);
fprintf('15:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nansum([1 NaN 3]);
fprintf('16:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nansum([1 2 NaN;4 NaN 6]);
fprintf('17:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nansum([1 2 NaN;4 NaN 6],2);
fprintf('18:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nansum([NaN NaN]);
fprintf('19:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmax([NaN NaN]);
fprintf('20:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmax([1 NaN 3],[],2);
fprintf('21:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmax([NaN NaN; 1 NaN]);
fprintf('22:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmin([NaN 1; NaN 2]);
fprintf('23:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = nanmin([4 NaN; 1 NaN],[],2);
fprintf('24:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = demean([1 2 3]);
fprintf('25:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = demean([1;2;6]);
fprintf('26:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = demean([1 2;3 7]);
fprintf('27:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = demean([1 NaN 3]);
fprintf('28:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = ndim(5);
fprintf('29:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = ndim([1 2]);
fprintf('30:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = ndim(ones(2,3));
fprintf('31:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = isint([1 2.5 -3 Inf NaN]);
fprintf('32:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = skewness([1 2 3 9;2 2 2 7;0 1 5 4]);
fprintf('33:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = kurtosis([1 2 3 9;2 2 2 7;0 1 5 4]);
fprintf('34:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = skewness([1 2 3 9]);
fprintf('35:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = kurtosis([1 2 3 9]);
fprintf('36:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = skewness([1 2 3 9;2 2 2 7;0 1 5 4],0);
fprintf('37:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = kurtosis([1 2 3 9;2 2 2 7;0 1 5 4],0);
fprintf('38:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = skewness([1 2 3 9;2 2 2 7;0 1 5 4],1,2);
fprintf('39:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = kurtosis([1 2 3 9;2 2 2 7;0 1 5 4],1,2);
fprintf('40:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
v = skewness([2 2 2]);
fprintf('41:'); fprintf(' %.17g', v); fprintf(' | %d', size(v)); fprintf('\n');
[v,k] = nanmax([NaN NaN; 1 NaN]); disp(v); disp(k);
try, v = nanmax([1 NaN],[0 2]); catch err, disp(err.message); end
try, nanmean(ones(2,2,2)); catch err, disp(err.message); end
warning('plain message'); warning('has %d format %s', 3, 'x'); warning('my:id', 'with id %d', 2); warning('100%% sure'); warning('a:b'); warning('single %d'); warning('trail\n'); warning("dq newline\n"); warning('');
warning('off', 'my:id'); warning('my:id', 'hidden'); warning('other:id','shown'); warning('on','my:id'); warning('my:id','back');
warning('off'); warning('hidden2'); warning('on'); warning('back2');
warning off all
warning('hidden3');
warning on
warning('back3');
try, fprintf(pi), catch err, disp('ERR'), end; try, fprintf(5,'x'), catch err, disp(err.message), end; 
fprintf(1,'one %d\n',1); fprintf('%d %d;\n', [1 2;3 4]); fprintf('%d\n', 2.5); fprintf('%5.3f|%-6s|%+d\n', pi, 'ab', 4); fprintf('%s=%g ', 'a', 1, 'bb', 2); fprintf('\n'); fprintf('%d %d\n', 1,2,3); fprintf('%i %u %x %o %E %G %c%c\n', 3, 4, 255, 8, 12345.678, 1e-10, 'hi'); fprintf('[%s]\n', ''); fprintf('%d\n', []); fprintf('%.10g\n', 1/3); printf('%d%%\n', 50); fprintf("dq\tx\n"); fprintf('%f %f %f\n', NaN, Inf, -Inf); fprintf('%d\n', true); fprintf(2,'to err\n'); fdisp(stdout,[1 2]); dprintf('dp %d', 3); skipline(); disp('after skip'); skipline(2); disp('z')
x = [pi 1;2 1000000];
disp(x)
format long
disp(x)
format short
disp(x)
format long
disp(pi)
format
disp(pi)
disp({'a','bc'})
disp([true false])
disp([])
for i=1:3, fprintf('loop %d\n', i); end
disp('@@END');
