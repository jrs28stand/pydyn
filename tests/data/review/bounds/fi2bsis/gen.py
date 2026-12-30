"""gen.py: writes the small rlb model with different tails; base(), data()."""
import sys
HEAD = """var y p r rn a u; varexo ey ep er;
parameters be si ka fp fy rho ra ru rlb hb;
be=0.99; si=1.5; ka=0.03; fp=1.8; fy=0.15; rho=0.6; ra=0.8; ru=0.5; rlb=-0.01; hb=0.2;
model;
#rgap=r-p(+1);
y=hb*y(-1)+(1-hb)*y(+1)-1/si*rgap+a;
p=be*p(+1)+ka*y+u;
rn=rho*r(-1)+(1-rho)*(fp*p+fy*y)+er;
[name='bound',relax='ELB'] r=rn;
[name='bound',bind='ELB'] r=rlb;
a=ra*a(-1)+ey;
u=ru*u(-1)+ep;
end;
occbin_constraints; name 'ELB'; bind rn<rlb; relax rn>rlb; end;
steady_state_model; y=0;p=0;r=0;rn=0;a=0;u=0; end;
steady;
"""
SH = "shocks; var ey; stderr .012; var ep; stderr .003; var er; stderr .002; end;\n"
def w(name, tail, head=HEAD, shocks=SH):
    open(name+'.mod','w').write(head+shocks+tail)
if __name__=='__main__':
    w("d0","")
