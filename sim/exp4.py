import numpy as np, math, json, time
import sim, sim2
from sim import process, SIG_P, TGT, conf_thr
t0=time.time()
sigr=math.sqrt(1.5)*SIG_P
Z=lambda p: __import__('scipy.stats',fromlist=['norm']).norm.ppf(p)

# ---------- X1: process-layer evasion budget vs window length (validates Proposition 1) ----------
Ws=[1,2,3,5,10,20]; BS=np.round(np.arange(0,4.01,0.25),2)
def stat(r,W):
    n=len(r)//W; return np.abs(r[:n*W].reshape(n,W).mean(1))
def bstar(det,tau=0.10):
    for i in range(len(det)):
        if det[i]>tau:
            if i==0: return 0.0
            x0,x1,y0,y1=BS[i-1],BS[i],det[i-1],det[i]; return float(x0+(tau-y0)*(x1-x0)/max(y1-y0,1e-9))
    return float(BS[-1])
bs={W:[] for W in Ws}; curves={W:[] for W in Ws}
for sd in range(1,9):
    P,Pr=process(sd); nb=0.5*(Pr[:,TGT-1]+Pr[:,TGT+1]); rb=Pr[:,TGT]-nb
    rng=np.random.default_rng(1000+sd)
    for W in Ws:
        cal=stat(rb[1000:6000],W); thr=conf_thr(cal,0.01); det=[]
        for b in BS:
            n=3000
            att=b*sigr+rng.normal(0,math.sqrt(1.5)*SIG_P,n)+rng.normal(0,0.03,n)
            det.append(float((stat(att,W)>thr).mean()))
        curves[W].append(det); bs[W].append(bstar(det))
za=Z(0.995); zb=Z(0.90); zb2=Z(0.905)
x1={'W':Ws,'b_emp_mean':[float(np.mean(bs[W])) for W in Ws],'b_emp_sd':[float(np.std(bs[W])) for W in Ws],
    'theory_hi':[float((za-zb)/math.sqrt(W)) for W in Ws],'theory_lo':[float((za-zb2)/math.sqrt(W)) for W in Ws],
    'BS':BS.tolist(),'curves':{str(W):np.mean(curves[W],0).tolist() for W in Ws}}
print('X1',[(W,round(m,2),round(h,2)) for W,m,h in zip(Ws,x1['b_emp_mean'],x1['theory_hi'])],time.time()-t0,flush=True)

# ---------- X2: gateway array size vs attacker antennas (tests the dimension condition) ----------
NRS=[2,4,8]; NAS=[1,2,4,8,16]; out={}
for Nr in NRS:
    sim.NR=Nr; sim2.NR=Nr
    for cap in [None,10.0]:
        out[f'{Nr}|{cap}']={Na:[] for Na in NAS}
    for sd in (1,2,3):
        S=sim2.build2(sd); R=S['roll']['gated']
        for cap in [None,10.0]:
            for Na in NAS:
                scx=sim2.att_csi(S,'mimic',Na=Na,kappa=0.02,cap_db=cap)
                out[f'{Nr}|{cap}'][Na].append(R.detect(scx,np.zeros_like(scx))['csi'])
        fpr=R.fpr(0.01,sim2.WT0,sim2.WT1)['csi']
    print('Nr',Nr,time.time()-t0,flush=True)
x2={k:{str(Na):float(np.mean(v)) for Na,v in d.items()} for k,d in out.items()}
# ---------- X3: lag-1/2/5 autocorrelation of the benign process residual (calibration period, seeds 1-5) ----------
ac=[]
for sd in range(1,6):
    P,Pr=process(sd); seg=Pr[1000:6000]; r=seg[:,TGT]-0.5*(seg[:,TGT-1]+seg[:,TGT+1]); r=r-r.mean()
    ac.append([float(np.corrcoef(r[:-k],r[k:])[0,1]) for k in (1,2,5)])
ac=np.array(ac); x3={'lags':[1,2,5],'mean':ac.mean(0).tolist(),'sd':ac.std(0).tolist(),'seeds':[1,2,3,4,5]}
json.dump({'x1':x1,'x2':x2,'x3_residual_autocorr':x3},open('./results/results_v4.json','w'),indent=1)
print(json.dumps(x2,indent=1))
