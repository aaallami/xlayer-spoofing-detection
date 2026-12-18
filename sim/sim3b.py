import numpy as np, json
from sim3 import *
res={}
for sd in (1,2,3,4,5):
    S=build2(sd); rng=np.random.default_rng(900+sd)
    for mode in ['gated','ungated']:
        for q in [0.5,0.8,0.95,1.0]:
            for d_end in [0.0625,0.25,1.0]:
                det,col=poison_run(S,mode,q,d_end,True,rng)
                res.setdefault(f'{mode}|q={q}|d={d_end}',[]).append([det,col])
out={k:{'detect':float(np.mean([x[0] for x in v])),'collateral_fpr':float(np.mean([x[1] for x in v]))} for k,v in res.items()}
json.dump(out,open('./results/results_v3_poison_q.json','w'),indent=1)
for k,v in out.items(): print(k,round(v['detect'],2),round(v['collateral_fpr'],2))
