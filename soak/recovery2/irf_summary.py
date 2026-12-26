import csv,json,collections,numpy as np
E=collections.defaultdict(list)
for r in csv.DictReader(open('data/irf.csv')):
    if r['size']=='own' and r['path_error']!='nan': E[r['model'],r['state'],r['method'],int(r['dataset'])].append(float(r['path_error'])*100)
C=collections.Counter(); 
for l in open('data/irf_failed.jsonl'):
    r=json.loads(l); k=r['key'].split('|'); C[k[0],k[2],r['state'],'long run' if 'Long-run' in r['text'] else r['text'][:45]]+=1
for k,v in sorted(C.items()): print('failed',k,v)
for mod,ms in(('borrow','abecd'),('nkbase','abed'),('nkbase','bed'),('sw','abe')):
    for s in('normal','other'):
        ds=[k for k in range(1,11) if all(E.get((mod,s,m,k)) for m in ms)]
        M={m:np.array([np.median(E[mod,s,m,k]) for k in ds]) for m in ms}
        print(mod,s,ds,{m:round(float(np.median(M[m]))) for m in ms},'mean',{m:round(float(M[m].mean())) for m in ms})
        for a,b in(('a','e'),('b','e'),('e','d'),('a','d'),('b','d')):
            if a in ms and b in ms and len(ds)>2: d=M[a]-M[b]; print('    %s-%s %.1f (%.1f) worse in %d of %d'%(a,b,d.mean(),d.std(ddof=1)/len(ds)**.5,(d>0).sum(),len(ds)),end='')
        print()
