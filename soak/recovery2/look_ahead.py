"""obc_pf_look_ahead on the study's models with series that begin late or have a gap, at the truth: look_ahead.py MODEL DATASETS SEEDS"""
import sys
from fit2 import *
name,ks,S=sys.argv[1],[int(k) for k in sys.argv[2].split(',')],int(sys.argv[3])
for k in ks:
    P=Problem(name,k,'d','me1-1'); tr,Q,rows,ys=problem(P.e,np.array(P.full)); Y0=(P.levels-ys).T; p=len(Y0)
    half=p//2+1
    for lab,sl in(('late: %d of %d series start in quarter 41'%(half,p),slice(0,40)),('gap: %d of %d series missing in quarters 61-100'%(half,p),slice(60,100))):
        Y=Y0.copy(); Y[p-half:,sl]=np.nan
        for on in(False,True):
            v=np.array([regime_particle_filter(tr,Y,P.R,Q,1000,700+s,obs_rows=rows,look_ahead=on,periods=False).log_likelihood for s in range(S)])
            print(name,k,lab,'look-ahead',on,'mean %.2f sd %.2f min %.1f log-mean-exp %.2f'%(v.mean(),v.std(ddof=1),v.min(),np.log(np.mean(np.exp(v-v.max())))+v.max()),flush=True)
        v=[]
        for s in range(6):
            try: v.append(float(en.enkf_filter(tr,Y,P.R,Q,en.settings(dict(members=MEMBERS,seed=s),''),obs_rows=rows).log_likelihood))
            except Exception as x: v.append(np.nan)
        print(name,k,lab,'ensemble mean %.2f sd %.2f failed %d'%(np.nanmean(v),np.nanstd(v),int(np.isnan(v).sum())),flush=True)
