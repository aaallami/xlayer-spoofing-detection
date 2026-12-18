import numpy as np, json, math, time, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = 3e8; FC = 2.4e9; LAM = C / FC
NR = 4; NS = 16; DF = 1.25e6
FREQ = (np.arange(NS) - NS / 2) * DF
T = 12000
ENR = (0, 1000); CAL = (1000, 6000); TEST = (6000, 9000); SHIFT = 9000; POST = (9000, 12000)
W = 5
ALPHA = 0.01
SIG_P = 0.05            # process sensor noise (bar)
TGT = 4                 # target sensor index (of 8)
POS = np.array([450.0, 60.0])  # target sensor position (m), gateway at origin


def cn(shape, rng):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / math.sqrt(2)


def steer(theta):
    return np.exp(1j * np.pi * np.arange(NR) * np.cos(theta))


class World:
    def __init__(self, seed, K=14, sigma_d=0.05, rho=0.999, snr_db=20.0, shift=True):
        r = np.random.default_rng(seed)
        self.r = r; self.K = K; self.G = np.zeros(2)
        self.scat = r.uniform([-200, -200], [900, 500], size=(K, 2))
        self.refl = 0.6 * cn(K, r)
        d = np.zeros((T, K), complex); x = np.zeros(K, complex)
        a = math.sqrt(1 - rho ** 2)
        noise = cn((T, K), r)
        for t in range(T):
            x = rho * x + a * sigma_d * noise[t]
            d[t] = x
        amp = self.refl * (1 + d)
        idx = r.choice(K, 3, replace=False)
        mult = np.ones(K, complex)
        mult[idx] = r.uniform(0.5, 1.5, 3) * np.exp(1j * r.uniform(0, 2 * np.pi, 3))
        if shift:
            amp[SHIFT:] = amp[SHIFT:] * mult
        self.amp = amp
        self.snr = 10 ** (snr_db / 10)
        Hl = self.H(POS, np.arange(*ENR))
        self.sig2 = np.mean(np.abs(Hl) ** 2) / self.snr

    def geo(self, p):
        p = np.asarray(p, float)
        dl = np.linalg.norm(p - self.G)
        th = np.arctan2(p[1] - self.G[1], p[0] - self.G[0])
        Alos = 0.7 * np.exp(-2j * np.pi * (FC + FREQ) * dl / C)[None, :] * steer(th)[:, None]
        A = np.zeros((self.K, NR, NS), complex)
        for k in range(self.K):
            L = np.linalg.norm(p - self.scat[k]) + np.linalg.norm(self.scat[k] - self.G)
            thk = np.arctan2(self.scat[k][1], self.scat[k][0])
            A[k] = (dl / L) * np.exp(-2j * np.pi * (FC + FREQ) * L / C)[None, :] * steer(thk)[:, None]
        return Alos, A

    def H(self, p, ts):
        Alos, A = self.geo(p)
        return Alos[None] + np.einsum('tk,krs->trs', self.amp[ts], A)

    def rx(self, H, rng):
        return H + math.sqrt(self.sig2) * cn(H.shape, rng)


def feats(h):
    u = h / np.linalg.norm(h, axis=1, keepdims=True)
    ph = u[:, 0:1, :] / np.abs(u[:, 0:1, :])
    return u * np.conj(ph)


def csi_score(h, tmpl):
    u = feats(h)
    return np.mean(np.sum(np.abs(u - tmpl[None]) ** 2, axis=1), axis=1)


def win_mean(x):
    n = len(x) // W
    return x[:n * W].reshape(n, W).mean(axis=1)


# ---------------- process layer ----------------
def process(seed):
    r = np.random.default_rng(seed + 99)
    sp = np.ones(T); t = 0
    while True:
        t += int(r.integers(300, 600))
        if t >= T: break
        sp[t:] = np.clip(1 + r.normal(0, 0.12), 0.7, 1.3)
    q = np.ones(T)
    for t in range(1, T):
        q[t] = q[t - 1] + (sp[t] - q[t - 1]) / 40
    x = np.arange(1, 9) / 8
    P = (60 - 4 * (q - 1))[:, None] - 20 * x[None, :] * q[:, None] ** 2
    t0 = 0
    while True:
        t0 += int(r.integers(500, 900))
        if t0 >= T - 200: break
        A = r.uniform(0.3, 0.8)
        for i in range(8):
            tt = np.arange(t0 + i, min(T, t0 + i + 300))
            P[tt, i] += A * (1 - 0.3 * x[i]) * np.exp(-(tt - t0 - i) / 30) * np.cos(0.3 * (tt - t0 - i))
    Pr = P + SIG_P * r.normal(size=P.shape)
    return P, Pr


def proc_residual_benign(Pr):
    nb = 0.5 * (Pr[:, TGT - 1] + Pr[:, TGT + 1])
    return Pr[:, TGT] - nb, nb


def proc_attack_residual(kind, Pr, ts, rng, b=0.2, sig_m=0.03):
    nb = 0.5 * (Pr[ts, TGT - 1] + Pr[ts, TGT + 1])
    if kind == 'naive':
        nom = 60 - 20 * (TGT + 1) / 8
        F = nom + rng.uniform(-1, 1, len(ts))
    elif kind == 'replay':
        F = Pr[ts - 150, TGT]
    else:  # process-consistent forgery
        F = nb + b + rng.normal(0, math.sqrt(1.5) * SIG_P, len(ts)) + rng.normal(0, sig_m, len(ts))
    return F - nb


def proc_stat(res):
    n = len(res) // W
    return np.abs(res[:n * W].reshape(n, W).mean(axis=1))


# ---------------- conformal ----------------
def pval(cal, s):
    cs = np.sort(cal)
    return (1 + (len(cs) - np.searchsorted(cs, s, side='left'))) / (len(cs) + 1)


def conf_thr(cal, alpha):
    cs = np.sort(cal); n = len(cs)
    k = int(math.ceil((n + 1) * (1 - alpha)))
    return cs[min(k, n) - 1] if k <= n else np.inf


class Detector:
    def __init__(self, sc_cal, sp_cal):
        n = len(sc_cal); h = n // 2
        idx = np.random.default_rng(0).permutation(n)
        i1, i2 = idx[:h], idx[h:]
        self.sc_all, self.sp_all = sc_cal, sp_cal
        self.sc1, self.sp1 = sc_cal[i1], sp_cal[i1]
        T2 = self.fisher(sc_cal[i2], sp_cal[i2])
        self.fisher_cal = T2

    def fisher(self, sc, sp):
        pc = pval(self.sc1, sc); pp = pval(self.sp1, sp)
        return -2 * (np.log(pc) + np.log(pp))

    def alarms(self, sc, sp, alpha=ALPHA):
        out = {}
        out['CSI-only'] = sc > conf_thr(self.sc_all, alpha)
        out['Process-only'] = sp > conf_thr(self.sp_all, alpha)
        pc = pval(self.sc_all, sc); pp = pval(self.sp_all, sp)
        out['OR (alpha/2 each)'] = (pc <= alpha / 2) | (pp <= alpha / 2)
        out['Fisher fused'] = self.fisher(sc, sp) > conf_thr(self.fisher_cal, alpha)
        return out


def roc(scores_benign, scores_att):
    thr = np.unique(np.concatenate([scores_benign, scores_att, [np.inf]]))
    fpr = np.array([(scores_benign >= t).mean() for t in thr])
    tpr = np.array([(scores_att >= t).mean() for t in thr])
    o = np.argsort(fpr)
    fpr, tpr = fpr[o], tpr[o]
    auc = np.trapezoid(tpr, fpr)
    return fpr, tpr, auc


# ---------------- attacker ----------------
PA_DEFAULT = POS + np.array([0.0, 30.0])


def own_channel(w, pa, ts, rng):
    return w.rx(w.H(pa, ts), rng)


def replay_channel(w, pa, ts, rng):
    Hl = w.H(POS, ts - 150); Ha = w.H(pa, ts)
    prod = Hl * Ha / np.sqrt(np.mean(np.abs(Ha) ** 2))
    return w.rx(prod, rng)


def mimic_channel(w, pa, ts, rng, Na, kappa):
    Ht = w.H(POS, ts)
    rms = math.sqrt(np.mean(np.abs(Ht) ** 2))
    est = Ht + kappa * rms * cn(Ht.shape, rng)
    G = np.stack([w.H(pa + np.array([0.4 * a, 0.0]), ts) for a in range(Na)], axis=-1)
    rg = math.sqrt(np.mean(np.abs(G) ** 2))
    Gh = G + kappa * rg * cn(G.shape, rng)
    Ghs = np.transpose(Gh, (0, 2, 1, 3)); Gs = np.transpose(G, (0, 2, 1, 3))
    y = np.transpose(est, (0, 2, 1))[..., None]
    GH = np.conj(np.swapaxes(Ghs, -1, -2))
    A = GH @ Ghs + 1e-3 * rg ** 2 * np.eye(Na)
    wv = np.linalg.solve(A, GH @ y)
    heff = (Gs @ wv)[..., 0]
    return w.rx(np.transpose(heff, (0, 2, 1)), rng)


# ---------------- experiment driver ----------------
def build(seed, **kw):
    w = World(seed, **kw)
    rng = np.random.default_rng(seed + 7)
    P, Pr = process(seed)
    ts_enr = np.arange(*ENR)
    tmpl = feats(w.rx(w.H(POS, ts_enr), rng)).mean(axis=0)
    ts_cal = np.arange(*CAL)
    sc_cal = win_mean(csi_score(w.rx(w.H(POS, ts_cal), rng), tmpl))
    rb, _ = proc_residual_benign(Pr)
    sp_cal = proc_stat(rb[ts_cal])
    det = Detector(sc_cal, sp_cal)
    ts_test = np.arange(*TEST)
    sc_ben = win_mean(csi_score(w.rx(w.H(POS, ts_test), rng), tmpl))
    sp_ben = proc_stat(rb[ts_test])
    ts_post = np.arange(*POST)
    sc_post = win_mean(csi_score(w.rx(w.H(POS, ts_post), rng), tmpl))
    sp_post = proc_stat(rb[ts_post])
    return dict(w=w, rng=rng, Pr=Pr, tmpl=tmpl, det=det, ts_test=ts_test,
                sc_ben=sc_ben, sp_ben=sp_ben, sc_post=sc_post, sp_post=sp_post)


def csi_attack_scores(S, kind, pa=PA_DEFAULT, Na=4, kappa=0.05):
    w, rng, ts = S['w'], S['rng'], S['ts_test']
    if kind == 'mimic':
        h = mimic_channel(w, pa, ts, rng, Na, kappa)
    elif kind == 'replay':
        h = replay_channel(w, pa, ts, rng)
    else:
        h = own_channel(w, pa, ts, rng)
    return win_mean(csi_score(h, S['tmpl']))


def run(seeds=(1, 2, 3), out='./results'):
    t00 = time.time()
    res = {}
    NA_L = [1, 2, 4, 8]; KAP_L = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]; B_L = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]
    D_L = [0.03, 0.06, 0.125, 0.25, 0.5, 1, 5, 50]
    cls_names = ['Naive spoof', 'Replay', 'Process-consistent forgery', 'Adaptive (CSI mimicry + process-consistent)']
    table = {n: {k: [] for k in ['CSI-only', 'Process-only', 'OR (alpha/2 each)', 'Fisher fused']} for n in cls_names}
    heat_na = np.zeros((len(NA_L), len(KAP_L), len(seeds)))
    heat_na_csi = np.zeros_like(heat_na)
    heat_b = np.zeros((len(B_L), len(KAP_L), len(seeds)))
    proc_b = np.zeros((len(B_L), len(seeds)))
    dist = np.zeros((len(D_L), len(seeds)))
    fpr_pre = []; fpr_post = []
    alphas = [0.01, 0.02, 0.05, 0.1]
    roc_store = {}
    for si, sd in enumerate(seeds):
        S = build(sd)
        det, rng, Pr, ts = S['det'], S['rng'], S['Pr'], S['ts_test']
        # conformal validity
        fp = []; fq = []
        for a in alphas:
            al = det.alarms(S['sc_ben'], S['sp_ben'], a)
            fp.append({k: float(v.mean()) for k, v in al.items()})
            al2 = det.alarms(S['sc_post'], S['sp_post'], a)
            fq.append({k: float(v.mean()) for k, v in al2.items()})
        fpr_pre.append(fp); fpr_post.append(fq)
        # attack classes (default capability)
        sc_cls = {
            'Naive spoof': csi_attack_scores(S, 'own'),
            'Replay': csi_attack_scores(S, 'replay'),
            'Process-consistent forgery': csi_attack_scores(S, 'own'),
            'Adaptive (CSI mimicry + process-consistent)': csi_attack_scores(S, 'mimic', Na=4, kappa=0.05)}
        sp_cls = {
            'Naive spoof': proc_stat(proc_attack_residual('naive', Pr, ts, rng)),
            'Replay': proc_stat(proc_attack_residual('replay', Pr, ts, rng)),
            'Process-consistent forgery': proc_stat(proc_attack_residual('forge', Pr, ts, rng, b=0.2)),
            'Adaptive (CSI mimicry + process-consistent)': proc_stat(proc_attack_residual('forge', Pr, ts, rng, b=0.2))}
        for n in cls_names:
            al = det.alarms(sc_cls[n], sp_cls[n])
            for k in table[n]:
                table[n][k].append(float(al[k].mean()))
            if si == 0:
                Tb = det.fisher(S['sc_ben'], S['sp_ben']); Ta = det.fisher(sc_cls[n], sp_cls[n])
                roc_store[n] = {
                    'CSI-only': roc(S['sc_ben'], sc_cls[n]),
                    'Process-only': roc(S['sp_ben'], sp_cls[n]),
                    'Fisher fused': roc(Tb, Ta)}
        # process-only vs payload b
        sp_b = {}
        for bi, b in enumerate(B_L):
            sp_b[b] = proc_stat(proc_attack_residual('forge', Pr, ts, rng, b=b))
            proc_b[bi, si] = det.alarms(np.zeros_like(sp_b[b]), sp_b[b])['Process-only'].mean()
        # evasion maps
        for ni, Na in enumerate(NA_L):
            for ki, kap in enumerate(KAP_L):
                scm = csi_attack_scores(S, 'mimic', Na=Na, kappa=kap)
                heat_na_csi[ni, ki, si] = det.alarms(scm, np.zeros_like(scm))['CSI-only'].mean()
                heat_na[ni, ki, si] = det.alarms(scm, sp_b[0.2])['Fisher fused'].mean()
                if Na == 4:
                    for bi, b in enumerate(B_L):
                        heat_b[bi, ki, si] = det.alarms(scm, sp_b[b])['Fisher fused'].mean()
        # distance sweep (naive, own channel, Na=1)
        for di, d in enumerate(D_L):
            pa = POS + np.array([d, 0.0])
            scd = csi_attack_scores(S, 'own', pa=pa)
            dist[di, si] = det.alarms(scd, np.zeros_like(scd))['CSI-only'].mean()
        print(f'seed {sd} done  {time.time() - t00:.0f}s', flush=True)

    # ablations: SNR and drift, adaptive attacker with kappa=0.05 and kappa=0.2, naive
    abl = []
    for label, kw in [('SNR 10 dB', dict(snr_db=10)), ('SNR 20 dB (default)', dict(snr_db=20)), ('SNR 30 dB', dict(snr_db=30)),
                      ('Drift 0.02', dict(sigma_d=0.02)), ('Drift 0.05 (default)', dict(sigma_d=0.05)), ('Drift 0.15', dict(sigma_d=0.15))]:
        row = {'setting': label}
        accum = {'naive_csi': [], 'mimic05_csi': [], 'mimic20_csi': [], 'mimic05_fused': [], 'fpr': []}
        for sd in seeds:
            S = build(sd, **kw); det = S['det']
            z = lambda s: np.zeros_like(s)
            scn = csi_attack_scores(S, 'own'); scm5 = csi_attack_scores(S, 'mimic', Na=4, kappa=0.05)
            scm20 = csi_attack_scores(S, 'mimic', Na=4, kappa=0.2)
            spf = proc_stat(proc_attack_residual('forge', S['Pr'], S['ts_test'], S['rng'], b=0.2))
            accum['naive_csi'].append(det.alarms(scn, z(scn))['CSI-only'].mean())
            accum['mimic05_csi'].append(det.alarms(scm5, z(scm5))['CSI-only'].mean())
            accum['mimic20_csi'].append(det.alarms(scm20, z(scm20))['CSI-only'].mean())
            accum['mimic05_fused'].append(det.alarms(scm5, spf)['Fisher fused'].mean())
            accum['fpr'].append(det.alarms(S['sc_ben'], S['sp_ben'])['Fisher fused'].mean())
        for k, v in accum.items():
            row[k] = float(np.mean(v))
        abl.append(row)
    print('ablations done', time.time() - t00, flush=True)

    # ---------- figures ----------
    plt.rcParams.update({'font.size': 9})
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    for a, n in zip(ax, cls_names):
        for k, c in zip(['CSI-only', 'Process-only', 'Fisher fused'], ['tab:blue', 'tab:orange', 'k']):
            f, t_, au = roc_store[n][k]
            a.plot(f, t_, c, label=f'{k} (AUC {au:.2f})')
        a.set_title(n.replace(' (', '\n('), fontsize=8); a.set_xlabel('FPR'); a.legend(fontsize=6, loc='lower right')
        a.set_xlim(0, 0.2)
    ax[0].set_ylabel('TPR (window level)')
    plt.tight_layout(); plt.savefig(f'{out}/fig1_roc.png', dpi=160); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, M, ylab, ylabs, ttl in [
        (ax[0], heat_na_csi.mean(2), 'Attacker antennas', NA_L, 'CSI-only detection prob.'),
        (ax[1], heat_na.mean(2), 'Attacker antennas', NA_L, 'Fused detection prob. (payload b=0.2 bar)'),
        (ax[2], heat_b.mean(2), 'Payload bias b (bar)', B_L, 'Fused detection prob. (Na=4)')]:
        im = a.imshow(M, vmin=0, vmax=1, cmap='viridis', aspect='auto')
        a.set_xticks(range(len(KAP_L))); a.set_xticklabels(KAP_L); a.set_yticks(range(len(ylabs))); a.set_yticklabels(ylabs)
        a.set_xlabel('Attacker channel-knowledge error (kappa)'); a.set_ylabel(ylab); a.set_title(ttl, fontsize=9)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                a.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', color='w' if M[i, j] < 0.6 else 'k', fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.02)
    plt.savefig(f'{out}/fig2_evasion_maps.png', dpi=160, bbox_inches='tight'); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    pre = {k: np.mean([[fp[i][k] for i in range(len(alphas))] for fp in fpr_pre], axis=0) for k in fpr_pre[0][0]}
    post = {k: np.mean([[fp[i][k] for i in range(len(alphas))] for fp in fpr_post], axis=0) for k in fpr_post[0][0]}
    ax[0].plot([0, 0.1], [0, 0.1], 'k--', lw=1)
    for k in pre: ax[0].plot(alphas, pre[k], 'o-', label=k)
    ax[0].set_title('Empirical FPR, stationary test'); ax[0].set_xlabel('target alpha'); ax[0].set_ylabel('FPR'); ax[0].legend(fontsize=6)
    ax[1].plot([0, 0.1], [0, 0.1], 'k--', lw=1)
    for k in post: ax[1].plot(alphas, post[k], 'o-', label=k)
    ax[1].set_title('Empirical FPR after environment shift'); ax[1].set_xlabel('target alpha')
    ax[2].semilogx(D_L, dist.mean(1), 'o-'); ax[2].axvline(LAM / 2, color='r', ls=':', label='lambda/2')
    ax[2].set_xlabel('Attacker offset from sensor (m)'); ax[2].set_ylabel('CSI-only detection prob.'); ax[2].set_title('Naive spoofer distance'); ax[2].legend()
    plt.tight_layout(); plt.savefig(f'{out}/fig3_validity_distance.png', dpi=160); plt.close()

    summ = {
        'attack_table': {n: {k: [float(np.mean(v)), float(np.std(v))] for k, v in table[n].items()} for n in cls_names},
        'process_only_vs_b': {str(b): float(proc_b[i].mean()) for i, b in enumerate(B_L)},
        'heat_na_fused': heat_na.mean(2).tolist(), 'heat_na_csi': heat_na_csi.mean(2).tolist(), 'heat_b_fused': heat_b.mean(2).tolist(),
        'NA': NA_L, 'KAPPA': KAP_L, 'B': B_L, 'dist_m': D_L, 'dist_detect': dist.mean(1).tolist(),
        'fpr_pre': {k: pre[k].tolist() for k in pre}, 'fpr_post': {k: post[k].tolist() for k in post}, 'alphas': alphas,
        'ablation': abl, 'auc_seed0': {n: {k: float(v[2]) for k, v in roc_store[n].items()} for n in cls_names},
        'lambda_half_m': LAM / 2}
    json.dump(summ, open(f'{out}/results.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    import os
    os.makedirs('./results', exist_ok=True)
    run()
