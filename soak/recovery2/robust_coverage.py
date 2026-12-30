"""Coverage of robust_std.py by setting, from the pieces that robust_check.py kept in /tmp/rc_MODEL.pkl."""
import pickle,numpy as np
from robust_std import combine
for m in('borrow','nkbase','sw'):
    A=pickle.load(open(f'/tmp/rc_{m}.pkl','rb'))
    for q in 'bae':
        R=[r for r in A if r['method']==q]
        if not R: continue
        E=np.array([np.array(r['est'])-r['truth'] for r in R]); sd=np.array([np.subtract(*np.percentile(e,[84,16]))/2 for e in E.T])
        print(m,q,len(R),'fit %.2f'%np.median([r['fit'] for r in R]),'s %.0f evals %d'%(np.median([r['s'] for r in R]),np.median([r['n'] for r in R])),'min ev',np.round(sorted(r['ev'].min() for r in R),2)[:12])
        cov=lambda S:'%.2f (width %.2f)'%((abs(E)<1.96*S).mean(),np.median(np.median(S,0)/sd))
        print('   now',cov(np.array([r['se_opg'] for r in R],float)),' oracle %.2f'%(abs(E)<1.96*sd).mean())
        for lags in(0,):
            for fl,sh in((.1,False),(.02,True),(.05,True),(.1,True),(.2,True),(.3,True)):
                o=[combine(r['parts'],r['names'],fl,lags,sh) for r in R]
                print('   lags',lags,'floor',fl,'sandwich',cov(np.array([x[1] for x in o])),'curv',cov(np.array([x[2] for x in o])),'scores',cov(np.array([x[3] for x in o])),'shrunk' if sh else 'raw','share %.2f'%np.median([x[6] for x in o]),'floored fits',sum(bool(x[5]) for x in o))
