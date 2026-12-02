function [r, J] = blk(x)
% 5 unknowns, block lower-triangular structure: {x1}, {x2,x3} coupled, {x4}, {x5} depends on x4 and x2
r = zeros(5,1);
r(1) = x(1)^3 - 8;
r(2) = x(2) + 0.5*x(3)^2 - x(1) - 1;
r(3) = exp(0.3*x(2)) - x(3) - 0.2*x(1);
r(4) = x(4) - 0.5*sin(x(1)) - 0.1;
r(5) = x(5)^2 + x(4)*x(5) - x(2) - 3;
J = zeros(5,5);
J(1,1) = 3*x(1)^2;
J(2,:) = [-1 1 x(3) 0 0];
J(3,:) = [-0.2 0.3*exp(0.3*x(2)) -1 0 0];
J(4,:) = [-0.5*cos(x(1)) 0 0 1 0];
J(5,:) = [0 -1 0 x(5) 2*x(5)+x(4)];
end
