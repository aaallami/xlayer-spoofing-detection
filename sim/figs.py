import json, math, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import norm

OUT='./figs/'
import os; os.makedirs(OUT, exist_ok=True)
v2=json.load(open('./results/results_v2.json'))
v3=json.load(open('./results/results_v3.json'))
v3q=json.load(open('./results/results_v3_poison_q.json'))
v4=json.load(open('./results/results_v4.json'))
home=json.load(open('./results/csi_drift_summary.json'))
l1=json.load(open('../level1/results.json'))

BLUE='#1f5fbf'; GREY='#8a8f98'; DARK='#2b2f36'; LG='#d5d8dd'; RED='#c0392b'; GREEN='#2e8b57'; ORG='#d98324'
plt.rcParams.update({'font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#555','axes.linewidth':0.8,'xtick.color':'#333','ytick.color':'#333','legend.frameon':False,'legend.fontsize':7.5,
    'figure.dpi':200,'savefig.dpi':200,'savefig.bbox':'tight','font.family':'DejaVu Sans'})
def save(fig,name): fig.savefig(OUT+name+'.pdf'); plt.close(fig)

# ---------------- Fig 1: architecture ----------------
fig,ax=plt.subplots(figsize=(7.2,4.1)); ax.set_xlim(0,128); ax.set_ylim(0,66); ax.axis('off')
def box(x,y,w,h,t,fc='#eef2f8',ec='#3a4a63',fs=6.6,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',fc=fc,ec=ec,lw=0.9))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',color=DARK,linespacing=1.3)
def arr(x0,y0,x1,y1,c='#3a4a63'):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=8,color=c,lw=0.9))
box(1,38,24,20,'Attacker classes\nA1 naive\nA2 replay\nA3 forged process value\nA4 adaptive CSI mimic\nA5 insider',fc='#fbeeee',ec='#a33b34',fs=5.9)
box(1,8,24,14,'Legitimate sensor i\nreports pressure P_i\n(claimed identity)',fc='#eef6ee',ec='#3d7a47',fs=6.4)
box(31,26,19,14,'Gateway\nN_r antennas\nCSI H_t + P_t',fc='#f4f4f6',ec='#555',fs=6.0)
arr(25,15,31,29); arr(25,48,31,38,c='#a33b34')
ax.text(23,31.5,'forged channel\nand/or value',fontsize=5.8,color='#a33b34',ha='center')
box(56,44,24,16,'CSI layer\nunit-norm, phase-aligned\nfeature vs. tracking\ntemplate; score S_c',fs=5.9)
box(56,6,24,16,'Process layer\nneighbour residual\nr = P_i - mean(P_i-1, P_i+1)\nscore S_p = |mean of r|',fs=5.8)
arr(50,36,56,50); arr(50,30,56,16)
box(86,44,24,16,'Rolling conformal\nthreshold, CSI layer\n(last 400 benign windows;\nalarmed ones excluded)',fs=5.7)
box(86,6,24,16,'Rolling conformal\nthreshold, process layer\n(same rule)',fs=6.1)
arr(80,52,86,52); arr(80,14,86,14)
box(86,26,24,14,'Fusion\nT = max(S_c/q_c, S_p/q_p)\nrolling conformal threshold\n(or union at alpha/2 per layer)',fc='#e8f0fb',ec=BLUE,fs=5.6)
arr(98,44,98,40); arr(98,22,98,26)
box(113,27,14,12,'Decision\nper window:\naccept,\nalarm or\ndefer',fc='#f1f7ef',ec='#3d7a47',fs=5.8)
arr(110,33,114,33)
ax.text(68,62.3,'CSI evasion needs N_a >= N_r, small kappa, power headroom',fontsize=6.0,color='#a33b34',ha='center')
ax.text(68,2.2,'process evasion needs bias b below b* = 1.28 s_r / sqrt(W)',fontsize=6.0,color='#a33b34',ha='center')
save(fig,'fig1_architecture')

# ---------------- Fig 2: baseline attack classes, two simulators ----------------
fig,axs=plt.subplots(1,2,figsize=(6.6,2.9),gridspec_kw={'width_ratios':[1.05,1]})
a=axs[0]
cls=['A1\nnaive','A2\nreplay','A3\nforgery\n(3.3 s_r)','A4\nadaptive\n(3.3 s_r)','A4\nadaptive\n(0.8 s_r)']
csi=[1.0,1.0,1.0,0.995,0.995]; proc=[0.973,0.642,1.0,1.0,0.245]; fus=[1.0,1.0,1.0,1.0,0.992]
x=np.arange(5); w=0.26
a.bar(x-w,csi,w,color=GREY,label='CSI only'); a.bar(x,proc,w,color=LG,edgecolor=GREY,lw=0.6,label='Process only'); a.bar(x+w,fus,w,color=BLUE,label='Fused')
a.set_xticks(x); a.set_xticklabels(cls,fontsize=6.6); a.set_ylim(0,1.12); a.set_ylabel('detection probability (window)')
a.set_title('(a) Level-2 simulator (5 seeds, W = 5)',loc='left'); a.legend(ncol=3,loc='upper center',bbox_to_anchor=(0.5,1.0),fontsize=6.8)
b=axs[1]
cls2=['A1\nnaive','A2\nreplay','A3\nstealth\n(1.5 s_r)','A4\nlearned CSI\n+ stealth','A5\ninsider']
c1=[0.854,0.863,0.88,0.0,0.01]; p1=[0.732,0.582,0.12,0.12,0.12]; f1=[0.947,0.876,0.84,0.10,0.08]
b.bar(x-w,c1,w,color=GREY); b.bar(x,p1,w,color=LG,edgecolor=GREY,lw=0.6); b.bar(x+w,f1,w,color=BLUE)
b.set_xticks(x); b.set_xticklabels(cls2,fontsize=6.6); b.set_ylim(0,1.12); b.set_title('(b) Level-1 oracle simulator (10 seeds, per packet; fused = Fisher)',loc='left')
for ax_ in axs: ax_.axhline(0.01,color=RED,lw=0.7,ls=':'); 
fig.tight_layout(); save(fig,'fig2_baseline')

# ---------------- Fig 3: evasion frontier heatmaps ----------------
KAP=v2['KAPPA']; NA=v2['NA']; H1=np.array(v2['heat_csi_only']); H2=np.array(v2['heat_fused_b0.05'])
fig,axs=plt.subplots(1,2,figsize=(6.6,2.7))
for a,H,t in [(axs[0],H1,'(a) CSI-only detection'),(axs[1],H2,'(b) fused, forged bias 0.8 s_r')]:
    im=a.imshow(H,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    a.set_xticks(range(len(KAP))); a.set_xticklabels([f'{k:g}' for k in KAP]); a.set_yticks(range(len(NA))); a.set_yticklabels(NA)
    a.set_xlabel('attacker channel-knowledge error kappa'); a.set_title(t,loc='left')
    for i in range(H.shape[0]):
        for j in range(H.shape[1]): a.text(j,i,f'{H[i,j]:.2f}',ha='center',va='center',fontsize=6.6,color='white' if H[i,j]>0.62 else DARK)
    a.spines[:].set_visible(False)
axs[0].set_ylabel('attacker transmit antennas N_a (gateway N_r = 4)')
cb=fig.colorbar(im,ax=axs,fraction=0.025,pad=0.02); cb.set_label('detection probability',fontsize=7.5)
save(fig,'fig3_frontier')

# ---------------- Fig 4: gateway array size ----------------
x2=v4['x2']; NAS=[1,2,4,8,16]; cols={2:'#7aa6e0',4:BLUE,8:'#0c2f66'}
fig,axs=plt.subplots(1,2,figsize=(6.6,2.7),sharey=True)
for a,cap,t in [(axs[0],'None','(a) unlimited transmit power'),(axs[1],'10.0','(b) 10 dB power headroom')]:
    for Nr in [2,4,8]:
        y=[x2[f'{Nr}|{cap}'][str(n)] for n in NAS]
        a.plot(range(5),y,'-o',color=cols[Nr],ms=3.5,lw=1.5,label=f'gateway N_r = {Nr}')
        a.axvline(NAS.index(Nr),color=cols[Nr],lw=0.6,ls=':')
    a.set_xticks(range(5)); a.set_xticklabels(NAS); a.set_xlabel('attacker transmit antennas N_a'); a.set_title(t,loc='left'); a.set_ylim(-0.03,1.05)
axs[0].set_ylabel('CSI-only detection probability')
axs[0].plot([],[],':',color='#555',lw=0.8,label='N_a = N_r'); axs[0].legend(loc='lower left',fontsize=6.8)
save(fig,'fig4_array')

# ---------------- Fig 5: headroom / age / SNR ----------------
cap=v2['cap_ablation_Na4_k0.02']; age=v2['knowledge_age_Na4_k0.02']; snr=v2['snr_ablation_k0.05_b0.05']
fig,axs=plt.subplots(1,3,figsize=(6.8,2.5))
a=axs[0]; ks=['0.0','5.0','10.0','20.0','None']; lab=['0','5','10','20','inf']
a.plot(range(5),[cap[k]['csi_only'] for k in ks],'-o',color=GREY,ms=3.5,label='CSI only'); a.plot(range(5),[cap[k]['fused_b0.05'] for k in ks],'-s',color=BLUE,ms=3.5,label='fused')
a.set_xticks(range(5)); a.set_xticklabels(lab); a.set_xlabel('power headroom (dB)'); a.set_ylabel('detection probability'); a.set_title('(a) transmit power',loc='left'); a.set_ylim(0,1.05); a.legend(loc='lower left',fontsize=6.8)
a=axs[1]; ks=['0','100','500','2000']
a.plot(range(4),[age[k]['csi_only'] for k in ks],'-o',color=GREY,ms=3.5); a.plot(range(4),[age[k]['fused_b0.05'] for k in ks],'-s',color=BLUE,ms=3.5)
a.set_xticks(range(4)); a.set_xticklabels(ks); a.set_xlabel('age of victim-channel estimate (packets)'); a.set_title('(b) knowledge age',loc='left'); a.set_ylim(0,1.05)
a=axs[2]; ks=['10','20','30']
a.plot(range(3),[snr[k]['csi_only'] for k in ks],'-o',color=GREY,ms=3.5); a.plot(range(3),[snr[k]['fused'] for k in ks],'-s',color=BLUE,ms=3.5)
a.set_xticks(range(3)); a.set_xticklabels(ks); a.set_xlabel('receiver SNR (dB)'); a.set_title('(c) SNR',loc='left'); a.set_ylim(0,1.05)
fig.tight_layout(); save(fig,'fig5_sweeps')

# ---------------- Fig 6: b* vs W ----------------
x1=v4['x1']; W=np.array(x1['W']); fig,ax=plt.subplots(figsize=(4.8,3.0))
Wf=np.linspace(1,20,100); za=norm.ppf(0.995); zb=norm.ppf(0.90); zb2=norm.ppf(0.905); zf=norm.ppf(1-0.0025)
ax.fill_between(Wf,(za-zb2)/np.sqrt(Wf),(za-zb)/np.sqrt(Wf),color=BLUE,alpha=0.18,lw=0,label='Proposition 1 (process only)')
ax.plot(Wf,(zf-zb)/np.sqrt(Wf),'--',color=DARK,lw=1.0,label='calibrated union (alpha/2 per layer)')
ax.errorbar(W,x1['b_emp_mean'],yerr=x1['b_emp_sd'],fmt='o',color=BLUE,ms=4.5,capsize=2.5,label='Level-2 simulation, process only (8 seeds)')
ax.plot([1],[1.35],'*',color=ORG,ms=10,label='Level-1 simulator, process only'); ax.plot([1],[1.6],'*',color=RED,ms=10,label='Level-1 simulator, fused')
ax.plot([5],[0.51],'D',color=GREEN,ms=5,label='Level-2, insider (fused)')
ax.set_xscale('log'); ax.set_xticks([1,2,3,5,10,20]); ax.set_xticklabels([1,2,3,5,10,20]); ax.set_xlabel('window length W (packets)'); ax.set_ylabel('evasion budget b* (units of s_r)')
ax.legend(loc='upper right',fontsize=6.6); ax.set_ylim(0,1.9)
save(fig,'fig6_bstar_W')

# ---------------- Fig 7: detection vs payload ----------------
BS=np.array(v3['b_grid_sigma']); D=v3['fused_detect_vs_b']
fig,ax=plt.subplots(figsize=(5.2,3.0))
ax.plot(BS,D['process only'],'-o',color=GREY,ms=3.5,lw=1.8,label='process only')
ax.plot(BS,D['insider'],'--',color=GREEN,lw=1.3,label='insider, fused')
ax.plot(BS,D['Na8_k0_uncapped'],':',color=ORG,lw=1.6,label='perfect mimic (N_a = 8, kappa = 0), fused')
ax.plot(BS,D['Na8_k0.05_cap20'],'-s',color=BLUE,ms=3.5,lw=1.6,label='imperfect mimic (N_a = 8, kappa = 0.05, 20 dB), fused')
bb=np.linspace(0,4,200); s=1/np.sqrt(5); tau=norm.ppf(0.995)*s
ax.plot(bb,norm.cdf((bb-tau)/s)+norm.cdf((-bb-tau)/s),color='k',lw=0.8,alpha=0.6,label='Gaussian theory, W = 5')
ax.axhline(0.10,color=RED,lw=0.8,ls=':'); ax.text(3.95,0.12,'evasion threshold (10% detection)',ha='right',fontsize=6.6,color=RED)
ax.axvline(0.575,color='#555',lw=0.7,ls='--'); ax.text(0.62,0.62,'Prop. 1:\nb* = 0.57-0.58',fontsize=6.6,color='#333')
ax.set_xlabel('forged bias b (units of s_r)'); ax.set_ylabel('detection probability (window, W = 5)'); ax.set_ylim(0,1.04); ax.legend(loc='lower right',fontsize=6.3)
save(fig,'fig7_payload')

# ---------------- Fig 8: proximity, two simulators ----------------
P=v3['proximity']; lam=P['lambda_fractions']; lam1=3e8/915e6
d1=np.array(l1['e3']['dgrid'])/lam1; c1=l1['e3']['tpr']['csi']; f1=l1['e3']['tpr']['fused']
fig,ax=plt.subplots(figsize=(5.2,3.0))
ax.plot(lam,P['csi_only'],'-o',color=BLUE,ms=3.8,lw=1.6,label='Level 2 (2.4 GHz, windows): CSI only')
ax.plot(lam,P['fused_b1.5sigma'],'--s',color=BLUE,ms=3.5,lw=1.2,alpha=0.8,label='Level 2: fused, bias 1.5 s_r')
ax.plot(d1,c1,'-o',color=ORG,ms=3.8,lw=1.6,label='Level 1 (915 MHz, per packet): CSI only')
ax.plot(d1,f1,'--s',color=ORG,ms=3.5,lw=1.2,alpha=0.8,label='Level 1: fused, bias 1.5 s_r')
ax.axvline(0.1,color='#555',lw=0.7,ls=':'); ax.text(0.105,0.04,'lambda/10',fontsize=6.6,color='#333')
ax.set_xscale('log'); ax.set_xlim(0.008,12); ax.set_xlabel('attacker offset from the sensor (wavelengths)'); ax.set_ylabel('detection probability'); ax.set_ylim(0,1.05); ax.legend(loc='lower right',fontsize=6.4)
save(fig,'fig8_proximity')

# ---------------- Fig 9: calibration validity (simulation) ----------------
f1s=v2['fpr_alpha0.01_stationary']; f2s=v2['fpr_alpha0.01_post_shift']
names=[('static CSI','Static\nCSI'),('static Fisher-free minp','Static\nfused (min-p)'),('static maxnorm','Static\nfused (max)'),('rolling-gated CSI','Rolling gated\nCSI'),('rolling-gated fused','Rolling gated\nfused'),('rolling-ungated CSI','Rolling ungated\nCSI'),('rolling-ungated fused','Rolling ungated\nfused')]
fig,ax=plt.subplots(figsize=(6.6,2.9)); x=np.arange(len(names)); w=0.36
s1=[f1s[k][0]*100 for k,_ in names]; e1=[f1s[k][1]*100 for k,_ in names]; s2=[f2s[k][0]*100 for k,_ in names]; e2=[f2s[k][1]*100 for k,_ in names]
ax.bar(x-w/2,s1,w,yerr=e1,color=LG,edgecolor=GREY,lw=0.6,capsize=2,label='stationary test'); ax.bar(x+w/2,s2,w,yerr=e2,color=BLUE,capsize=2,label='after environment change')
ax.set_yscale('log'); ax.set_ylim(0.2,200); ax.axhline(1,color=RED,lw=0.8,ls='--'); ax.text(6.55,1.15,'target 1%',color=RED,fontsize=6.8,ha='right')
for i,(a_,b_) in enumerate(zip(s1,s2)): ax.text(i-w/2,a_*1.25,f'{a_:.1f}',ha='center',fontsize=6.2); ax.text(i+w/2,b_*1.25,f'{b_:.1f}',ha='center',fontsize=6.2)
ax.set_xticks(x); ax.set_xticklabels([n for _,n in names],fontsize=6.6); ax.set_ylabel('false-alarm rate (%, log scale)'); ax.legend(loc='upper right',fontsize=6.8,ncol=2,bbox_to_anchor=(1,1.12))
save(fig,'fig9_calibration_sim')

# ---------------- Fig 10: Lab 24 days ----------------
static=[1.306,1.24,3.006,4.366,5.109,4.664,3.685,3.647,1.834,1.666,1.734,1.431,1.778,1.842,1.926,1.928,2.06,1.274,1.485,3.347,2.003,1.025,0.984,0.771]
daily=[1.175,0.783,29.417,0.536,0.855,3.541,0.319,0.564,0.056,0.09,0.342,0.159,1.244,0.313,0.129,4.702,0.978,1.2,0.964,1.807,2.17,0.141,0.601,0.434]
track=[0.914,0.979,1.043,1.024,1.043,1.052,1.033,1.128,1.045,0.974,0.962,0.997,1.113,1.023,1.008,1.057,0.966,0.857,1.147,1.01,1.063,1.007,1.098,1.06]
win=[12,55,21,262,201,36,196,190,159,154,125,135,140,112,126,106,120,309,232,250,301,160,159,159]
fig,axs=plt.subplots(1,2,figsize=(6.8,2.9),gridspec_kw={'width_ratios':[1.6,1]})
a=axs[0]; d=np.arange(24)
a.plot(d,daily,'--o',color=GREY,ms=2.8,lw=1.0,label='daily re-enrolment'); a.plot(d,track,'-',color='#4a4f58',lw=1.6,label='tracking, rolling calibration'); a.plot(d,static,'-o',color=BLUE,ms=3,lw=1.8,label='static day-1 template')
a.axhline(1,color=RED,lw=0.8,ls=':'); a.set_yscale('log'); a.set_ylim(0.04,50); a.set_xlabel('day of recording'); a.set_ylabel('false-alarm rate (%, log scale)'); a.set_title('(a) 24 days, benign traffic',loc='left')
a.annotate('29.4% (21 windows)',xy=(2,29.4),xytext=(4.5,24),fontsize=6.6,arrowprops=dict(arrowstyle='-',lw=0.5,color='#555')); a.annotate('5.1% peak',xy=(4,5.1),xytext=(6.2,9),fontsize=6.6,color=BLUE,arrowprops=dict(arrowstyle='-',lw=0.5,color=BLUE))
a.legend(loc='upper right',fontsize=6.4,ncol=1)
b=axs[1]; b.scatter(win,daily,s=14,color=GREY,zorder=3); b.set_xscale('log'); b.set_yscale('log'); b.axvline(99,color=RED,lw=0.8,ls='--'); b.text(104,35,'99 windows\n(threshold exists\nat alpha = 1%)',fontsize=6.2,color=RED,va='top'); b.axhline(1,color=RED,lw=0.6,ls=':')
b.set_xlabel('calibration windows'); b.set_ylabel('false-alarm rate (%)'); b.set_title('(b) calibration size',loc='left'); b.set_xlim(8,500); b.set_ylim(0.04,50)
fig.tight_layout(); save(fig,'fig10_lab')

# ---------------- Fig 11: Home calibration per location ----------------
pp=home['home']['per_point']; idx=np.argsort([p['FPR_crossday'] for p in pp]); P_=[pp[i] for i in idx]
fig,axs=plt.subplots(1,2,figsize=(6.8,3.0),gridspec_kw={'width_ratios':[1.5,1]})
a=axs[0]; y=np.arange(len(P_))
for k,(key,c,m,lab) in enumerate([('FPR_sameday',GREY,'o','same day'),('FPR_crossday',RED,'s','next day, day-1 calibration'),('FPR_reenrolled',BLUE,'D','next day, re-enrolled')]):
    a.scatter([p[key]*100 for p in P_],y,s=14,color=c,marker=m,label=lab,zorder=3)
for i,p in enumerate(P_): a.plot([p['FPR_sameday']*100,p['FPR_crossday']*100],[i,i],color=LG,lw=0.8,zorder=1)
a.axvline(1,color=RED,lw=0.7,ls=':'); a.set_yticks(y); a.set_yticklabels([f"{int(p['point'])}" for p in P_],fontsize=6); a.set_ylabel('reference location'); a.set_xlabel('false-alarm rate on the legitimate location (%)'); a.set_title('(a) calibration across days',loc='left'); a.legend(loc='lower right',fontsize=6.3)
b=axs[1]; fe=home['home_feature_diagnostics']; fa=home['home_A3_fusion']; sub=home['home_A3_subspace']
rows=[('RSSI only',0.9937,0.9174),('weighted\n0.75 RSSI',fa[3]['AUC same-day (median)'],fa[3]['AUC cross-day (median)']),('shape +\nRSSI',0.8785,0.5457),('shape only',0.7687,0.4376),('complex CSI',0.5452,0.5082),('subspace\n(unseen)',sub[3]['AUC same-day (median)'],sub[3]['AUC cross-day (median)'])]
yy=np.arange(len(rows))[::-1]
b.barh(yy+0.18,[r[1] for r in rows],0.34,color=LG,edgecolor=GREY,lw=0.6,label='same day'); b.barh(yy-0.18,[r[2] for r in rows],0.34,color=BLUE,label='next day')
b.set_yticks(yy); b.set_yticklabels([r[0] for r in rows],fontsize=6.4); b.axvline(0.5,color=RED,lw=0.7,ls=':'); b.set_xlim(0.3,1.02); b.set_xlabel('median pairwise AUC'); b.set_title('(b) location separability',loc='left'); b.legend(loc='lower right',fontsize=6.3)
fig.tight_layout(); save(fig,'fig11_home')

# ---------------- Fig 12: poisoning ----------------
P3=v3['poisoning_strike_detection_and_collateral_fpr']
def get(mode,q,d):
    if q in (0.2,0.5): k=f'{mode}|d={d}|creep q={q:.1f}'; v=P3[k]; return v['detect'][0],v['collateral_fpr'][0]
    k=f'{mode}|q={q}|d={d}'; v=v3q[k]; return v['detect'],v['collateral_fpr']
conds=[('mixed\ntraffic',[(0.2,0.0625),(0.2,0.25),(0.2,1.0),(0.5,0.0625),(0.5,0.25),(0.5,1.0)]),
       ('>= 80%\n0.5 lambda',[(0.8,0.0625),(0.95,0.0625),(1.0,0.0625)]),
       ('>= 80%\n2 lambda',[(0.8,0.25),(0.95,0.25),(1.0,0.25)]),
       ('>= 80%\n8 lambda',[(0.8,1.0),(0.95,1.0),(1.0,1.0)])]
fig,axs=plt.subplots(1,2,figsize=(6.8,2.9),sharey=True); x=np.arange(4); w=0.34
for a,idx,t in [(axs[0],0,'(a) attacker detected at strike'),(axs[1],1,'(b) legitimate device falsely flagged')]:
    for j,(mode,c,lab) in enumerate([('gated',BLUE,'gated template'),('ungated',GREY,'ungated template')]):
        mean=[];lo=[];hi=[]
        for _,lst in conds:
            vals=[get(mode,q,d)[idx] for q,d in lst]; mean.append(np.mean(vals)); lo.append(max(0,np.mean(vals)-min(vals))); hi.append(max(0,max(vals)-np.mean(vals)))
        a.bar(x+(j-0.5)*w,mean,w,color=c,yerr=[lo,hi],capsize=2,label=lab)
    a.set_xticks(x); a.set_xticklabels([c[0] for c in conds],fontsize=6.8); a.set_xlabel('attacker share of traffic / final distance',fontsize=7); a.set_title(t,loc='left'); a.set_ylim(0,1.12)
axs[0].set_ylabel('fraction of windows'); axs[0].legend(loc='upper center',fontsize=6.6,ncol=1)
fig.tight_layout(); save(fig,'fig12_poison')
print('figs done')
