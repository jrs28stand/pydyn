import numpy as np
from scipy import sparse
def read_calls(fn):
    d=np.fromfile(fn,dtype='<f8'); out=[]; p=0
    while p<len(d):
        n=int(d[p]); p+=1; x=d[p:p+n].copy(); p+=n
        m=int(d[p]); p+=1; r=d[p:p+m].copy(); p+=m
        has=int(d[p]); p+=1; A=None
        if has == 1:
            N=int(d[p]); nnz=int(d[p+1]); p+=2
            i=d[p:p+nnz].astype(int)-1; j=d[p+nnz:p+2*nnz].astype(int)-1; v=d[p+2*nnz:p+3*nnz]; p+=3*nnz
            A=sparse.csc_matrix((v,(i,j)),shape=(N,N))
        out.append((x,r,A) if has != 2 else (x,r,'same'))
    return out
