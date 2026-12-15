import numpy as np
from scipy.io import savemat
r=np.random.default_rng(5)
cases={}
cases['sq']=r.standard_normal((6,6))
B=r.standard_normal((7,3)); cases['rankdef']=B@r.standard_normal((3,7))
cases['tall']=r.standard_normal((9,4))
cases['wide']=r.standard_normal((3,8))
cases['zero']=np.zeros((4,3))
cases['sing']=np.array([[1.,2,3],[2,4,6],[1,0,1]])
cases['near']=np.diag([1,1e-8,1e-20,1.]) + 0.0
cases['big']=r.standard_normal((30,30))
savemat('cases.mat',cases)
