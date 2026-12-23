function [ys,params,check] = m12u_steadystate(ys,exo,M_,options_)
  params = M_.params; check = 0;
  alph = params(1); delt = params(2);
  if user_has_matlab_license('optimization_toolbox')
      k = 0;
  else
      f = @(k) 0.2*k^alph - delt*k;
      [k, check] = fsolve(@(k) 0.2*k.^alph - delt*k, 2);
  end
  z = gamrnd(1,1);
  ys(1) = k^alph;
  ys(2) = k;
end
