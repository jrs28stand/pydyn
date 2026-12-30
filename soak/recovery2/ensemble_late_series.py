"""Ensemble filter with series that begin late or have a gap, against the exact likelihood of a linear model (run from the repository root)."""
import sys,tempfile,pathlib,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'tests')
import numpy as np
from test_obc_ahead import _many_problem,_cut,_periods,en
from pydyn.obc_pf import regime_particle_filter
_,tr,rows,Q,Y,R=_many_problem(pathlib.Path(tempfile.mkdtemp()),10,60,1)
print('series',len(Y),'states',tr.h.ghxs.shape[0],flush=True)
for lab,Z in(('complete',Y),('8 of 12 late, quarter 21',_cut(Y,(slice(2,10),slice(0,20)))),('8 of 12 missing 21-40',_cut(Y,(slice(2,10),slice(20,40))))):
    ex=_periods(tr,rows,Z,R); t=20 if 'late' in lab else 40
    for N in(400,2000):
        for d in('gaussian','importance'):
            v=[]
            for s in range(8 if N==400 else 4):
                try: v.append(-np.asarray(en.enkf_filter(tr,Z,R,Q,en.settings(dict(members=N,seed=s,density=d),''),obs_rows=rows).lik)-ex)
                except Exception as x: v.append(np.full(60,np.nan))
            v=np.array(v); e=v.sum(1)
            print(lab,d,N,'error mean %.1f sd %.1f'%(np.nanmean(e),np.nanstd(e,ddof=1)),'' if lab=='complete' else 'in the quarter of arrival %.1f'%np.nanmean(v[:,t]),'failed',int(np.isnan(e).sum()),flush=True)
    for on in(False,True): print(lab,'particle 500 look-ahead',on,'error mean %.1f'%np.mean([regime_particle_filter(tr,Z,R,Q,500,s,obs_rows=rows,check=False,look_ahead=on).log_likelihood-ex.sum() for s in range(6)]),flush=True)
