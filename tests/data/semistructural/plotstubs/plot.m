% test stub: keeps what is plotted
function h = plot(x, y, varargin)
  global PLOTTED
  PLOTTED{end+1} = y;
  h = 1;
end
