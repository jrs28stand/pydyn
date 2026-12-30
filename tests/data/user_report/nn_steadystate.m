function [ys, params, check] = nn_steadystate(ys, exo, M_, options_)
  params = M_.params; check = 0;
  total = 0; n = 0; v = [1 2 3];
  for k = 1:3
    add(k);
  end
  t = twice(5);
  x = fzero(@gap, [0 100]);
  [a, b] = outer_two(x);
  ys = [total; n; t; x; v(2); a + b; z];
  function add(k)
    total = total + k;
    n = n + 1;
    local_only = 7;
    v(2) = v(2) + local_only;
  end
  function r = twice(k)
    add(k);
    add(k);
    r = total;
    z = 11;
  end
  function r = gap(x)
    r = x - total;
    z = z + 0;
  end
  function [p, q] = outer_two(x)
    p = x; q = n;
  end
  z = z + 1;
end
