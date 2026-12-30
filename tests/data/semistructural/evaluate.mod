// --+ options: json=compute +--
var y x z w q r s t u v m;
varexo e1 e2 e3 nodata;
parameters a b c d;
a = 0.3; b = -0.7/3; c = 1.1; d = 0.123456789012345678;

model;
[name='y'] y = a*w(-1) + b*x + c*exp(-z(-1)) + e1;
[name='x'] log(x) = a*log(z) - d*y(-1)^2/(1+z) + e2;
[name='z'] diff(z) = b*diff(y(-1)) + abs(w)^d + e3;
[name='w'] diff(log(w)) = a*diff(log(q)) + c*z/10 + 0.5*y(+1);
[name='q'] diff(diff(q)) = a*r + b*s(-1) + e1;
[name='r'] diff(diff(log(r))) = a*0.01*diff(y) + nodata + m(-2)*c;
[name='s'] s = a + b*m + c*m(-1) + d*y(-3) + sqrt(c)*x - -y^2 + 2^d;
[name='t'] t = diff(diff(x)) + y(-1)*z(+2) - exp(diff(log(z)));
[name='u'] u = 0*y + e2/(c^2)^a;
[name='v'] v = x;
[name='m'] m = y;
end;

verbatim;
  T = 40;
  data = zeros(T, 9);
  for i=1:T
    for j=1:9
      data(i,j) = 1.5 + 0.3*sin(i*j*0.7) + 0.01*i + j*0.05;
    end
  end
  ds = dseries(data, dates('2000Q1'), {'y';'x';'z';'w';'q';'r';'s';'e1';'e2'});
  o1 = equation.evaluate(ds, {'y';'x';'z';'w';'q';'r'}, dates('2000Q3'));
  o2 = equation.evaluate(ds, {'s';'t';'u'}, dates('2000Q1'), dates('2009Q4'));
  o3 = equation.evaluate(ds, {'y';'z';'w';'q';'r';'s';'t'}, dates('2001Q1'), dates('2007Q4'));
  o4 = equation.evaluate(ds, 'z', dates('2002Q1'));
  [o5, js] = equation.evaluate(ds, 'v', [], dates('2003Q4'));
  o6 = equation.evaluate(o5, 'x', dates('2001Q1'), [], js);
  d1 = o1.data; d2 = o2.data; d3 = o3.data; d4 = o4.data; d5 = o5.data; d6 = o6.data;
  n1 = o1.name; n2 = o2.name;
  x = struct('d1',d1,'d2',d2,'d3',d3,'d4',d4,'d5',d5,'d6',d6); x.n1 = n1; x.n2 = n2;
  save('-v7', 'out.mat', 'x');
end;
