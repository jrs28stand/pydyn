// --+ options: json=compute, stochastic +--
var ffr unrate cpi;
varexo e1 e2 e3;
parameters a b c d;
a = 0.5; b = -0.3; c = 0.2; d = 0.7;
model;
[name='ffr'] ffr = a*ffr(-1) + b*unrate(-2) + c*log(cpi) + d*diff(cpi(-1)) + e1;
[name='u'] unrate = 0.5*unrate(-1) + e2;
[name='c'] cpi = 0.5*cpi(-1) + e3;
end;
verbatim;
  global PLOTTED
  PLOTTED = {};
  t = (1:12)';
  ds1 = dseries([cos(t*0.7), sin(t*1.3), 3+cos(t*2.1), 0.1*sin(t)], dates('2000Q1'), {'ffr'; 'unrate'; 'cpi'; 'e1'});
  ds0 = dseries([zeros(12,1), 0.1*ones(12,1), 2+0.01*t, zeros(12,1)], dates('2000Q1'), {'ffr'; 'unrate'; 'cpi'; 'e1'});
  plot_contributions ffr ds1 ds0 ;
  x = struct();
  if isempty(PLOTTED)
    x.neg = []; x.pos = []; x.total = [];
  else
    x.neg = PLOTTED{1}; x.pos = PLOTTED{2}; x.total = PLOTTED{3};
  end
  save('-v7', 'out.mat', 'x');
end;
