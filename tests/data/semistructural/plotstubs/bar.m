% test stub: keeps what is plotted
function h = bar(x, y, varargin)
  global PLOTTED
  PLOTTED{end+1} = y;
  h = ones(columns(y), 1);
end
