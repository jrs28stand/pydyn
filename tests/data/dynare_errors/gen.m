addpath('/home/claude/dl/src72/matlab');
global M_
M_.param_names = {'alpha'; 'beta'; 'gamma'};
o.qz_zero_threshold = 1e-6; o.linear = 0;
ol = o; ol.linear = 1;
fid = fopen('/tmp/errmsg/octave_messages.txt', 'w');
cases = {};
for c = [0:7 9:450], cases{end+1} = {[c 0.123456 7], o}; end
cases{end+1} = {[20 NaN], o}; cases{end+1} = {[20 Inf], ol}; cases{end+1} = {[21 12.5], o};
cases{end+1} = {[8 0], o}; cases{end+1} = {[8 3 1], o}; cases{end+1} = {[7 0], struct('qz_zero_threshold', 1e-3, 'linear', 0)};
cases{end+1} = {[2 -3 25], o}; cases{end+1} = {[51 0.5 1.25], o};
for k = 1:numel(cases)
  info = cases{k}{1}; opt = cases{k}{2};
  m = get_error_message(info, opt);
  fprintf(fid, '#CASE %s|%d\n', sprintf('%.17g ', info), opt.linear + 2*(opt.qz_zero_threshold ~= 1e-6));
  fprintf(fid, '%s\n#END\n', m);
end
fclose(fid);
