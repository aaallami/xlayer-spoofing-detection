import numpy as np, json, math, time, os
from sim import *   # World, feats, process, proc_*, conf_thr, pval, win_mean, replay_channel, own_channel, constants
import matplotlib.pyplot as plt

OUT = './results'
M_ROLL = 400                       # rolling calibration memory (windows)
W0 = CAL[0] // W                   # first window index with calibration data
WT0, WT1 = TEST[0] // W, TEST[1] // W
WP0, WP1 = POST[0] // W, POST[1] // W


def mimic2(w, pa, ts, rng, Na, kappa, cap_db=10.0, age=0):
    Ht = w.H(POS, np.clip(ts - age, 0, None))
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
    if cap_db is not None:
        nw = np.linalg.norm(wv[..., 0], axis=-1)
        gain = np.linalg.norm(Ghs, axis=(-2, -1))
        hn = np.linalg.norm(y[..., 0], axis=-1)
        c = math.sqrt(10 ** (cap_db / 10)) * hn / gain
        wv = wv * np.minimum(1.0, c / np.maximum(nw, 1e-12))[..., None, None]
    heff = (Gs @ wv)[..., 0]
    return w.rx(np.transpose(heff, (0, 2, 1)), rng)


def pt_score(h, tm):
    u = feats(h)
    return np.mean(np.sum(np.abs(u - tm) ** 2, axis=1), axis=1)


def tmpl_traj(U, tmpl0, eta=0.01, gate=3.0):
    tr = np.empty_like(U); t = tmpl0.copy()
    ema = np.mean(np.sum(np.abs(U[:ENR[1]] - tmpl0[None]) ** 2, axis=1))
    for k in range(len(U)):
        tr[k] = t
        sc = np.mean(np.sum(np.abs(U[k] - t) ** 2, axis=0))
        if gate is None or sc < gate * ema:
            t = (1 - eta) * t + eta * U[k]
            ema = 0.99 * ema + 0.01 * sc
    return tr


def roll_thr(x, alpha, M=M_ROLL):
    thr = np.full(len(x), np.nan)
    for k in range(W0, len(x)):
        thr[k] = conf_thr(x[max(0, k - M):k], alpha)
    return thr


def roll_med(x, M=M_ROLL, q=0.95):
    m = np.full(len(x), np.nan)
    for k in range(W0, len(x)):
        m[k] = np.quantile(x[max(0, k - M):k], q)
    return m


class Roll:
    """Rolling-calibrated detectors for one template trajectory."""

    def __init__(self, sc_leg, sp_leg, alphas):
        self.sc, self.sp = sc_leg, sp_leg
        self.mc, self.mp = roll_med(sc_leg), roll_med(sp_leg)
        self.T = np.maximum(sc_leg / self.mc, sp_leg / self.mp)
        self.thr = {a: dict(csi=roll_thr(sc_leg, a), proc=roll_thr(sp_leg, a), fused=roll_thr(self.T, a),
                            csi_h=roll_thr(sc_leg, a / 2), proc_h=roll_thr(sp_leg, a / 2)) for a in alphas}

    def fpr(self, a, lo, hi):
        sl = slice(lo, hi)
        t = self.thr[a]
        return dict(csi=float((self.sc[sl] > t['csi'][sl]).mean()),
                    proc=float((self.sp[sl] > t['proc'][sl]).mean()),
                    fused=float((self.T[sl] > t['fused'][sl]).mean()),
                    orr=float(((self.sc[sl] > t['csi_h'][sl]) | (self.sp[sl] > t['proc_h'][sl])).mean()))

    def detect(self, sc_att, sp_att, a=ALPHA, w0=WT0):
        n = len(sc_att); idx = np.arange(w0, w0 + n)
        t = self.thr[a]
        Tatt = np.maximum(sc_att / self.mc[idx], sp_att / self.mp[idx])
        return dict(csi=float((sc_att > t['csi'][idx]).mean()), proc=float((sp_att > t['proc'][idx]).mean()),
                    fused=float((Tatt > t['fused'][idx]).mean()),
                    orr=float(((sc_att > t['csi_h'][idx]) | (sp_att > t['proc_h'][idx])).mean()))


class Static:
    """Static calibration baselines (min-p and max-norm), same data split as before."""

    def __init__(self, sc_cal, sp_cal):
        n = len(sc_cal); idx = np.random.default_rng(0).permutation(n); h = n // 2
        i1, i2 = idx[:h], idx[h:]
        self.sc1, self.sp1 = sc_cal[i1], sp_cal[i1]
        self.mc, self.mp = np.median(sc_cal), np.median(sp_cal)
        self.sc_all, self.sp_all = sc_cal, sp_cal
        self.cal_minp = self.minp(sc_cal[i2], sp_cal[i2])
        self.cal_max = self.mx(sc_cal, sp_cal)

    def minp(self, sc, sp):
        return -np.log(np.minimum(pval(self.sc1, sc), pval(self.sp1, sp)))

    def mx(self, sc, sp):
        return np.maximum(sc / self.mc, sp / self.mp)

    def alarm(self, sc, sp, a=ALPHA):
        return dict(csi=float((sc > conf_thr(self.sc_all, a)).mean()), proc=float((sp > conf_thr(self.sp_all, a)).mean()),
                    minp=float((self.minp(sc, sp) > conf_thr(self.cal_minp, a)).mean()),
                    maxnorm=float((self.mx(sc, sp) > conf_thr(self.cal_max, a)).mean()))


def build2(seed, **kw):
    w = World(seed, **kw)
    rng = np.random.default_rng(seed + 7)
    P, Pr = process(seed)
    hs = w.rx(w.H(POS, np.arange(T)), rng)
    U = feats(hs)
    tmpl0 = U[:ENR[1]].mean(axis=0)
    rb, _ = proc_residual_benign(Pr)
    sp_leg = proc_stat(rb)
    S = dict(w=w, rng=rng, Pr=Pr, U=U, tmpl0=tmpl0, sp_leg=sp_leg, sc={}, tr={})
    tr_static = np.broadcast_to(tmpl0, U.shape)
    for name, tr in [('static', tr_static), ('gated', tmpl_traj(U, tmpl0, gate=3.0)), ('ungated', tmpl_traj(U, tmpl0, gate=None))]:
        S['tr'][name] = tr
        S['sc'][name] = win_mean(np.mean(np.sum(np.abs(U - tr) ** 2, axis=1), axis=1))
    S['static_det'] = Static(S['sc']['static'][W0:WT0], sp_leg[W0:WT0])
    S['roll'] = {n: Roll(S['sc'][n], sp_leg, [0.01, 0.05]) for n in ['gated', 'ungated']}
    return S


def att_csi(S, kind, mode='gated', pa=PA_DEFAULT, Na=4, kappa=0.05, cap_db=10.0, age=0):
    w, rng = S['w'], S['rng']; ts = np.arange(*TEST)
    if kind == 'mimic':
        h = mimic2(w, pa, ts, rng, Na, kappa, cap_db, age)
    elif kind == 'replay':
        h = replay_channel(w, pa, ts, rng)
    else:
        h = own_channel(w, pa, ts, rng)
    return win_mean(pt_score(h, S['tr'][mode][ts]))


def att_proc(S, kind, b=0.2, sig_m=0.03):
    return proc_stat(proc_attack_residual(kind, S['Pr'], np.arange(*TEST), S['rng'], b=b, sig_m=sig_m))


def run(seeds=(1, 2, 3, 4, 5)):
    t00 = time.time()
    NA_L = [1, 2, 4, 8]; KAP_L = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]; B_L = [0.0, 0.05, 0.1, 0.2, 0.4]
    CAP_L = [0.0, 5.0, 10.0, 20.0, None]; AGE_L = [0, 100, 500, 2000]
    val = {k: [] for k in ['static CSI', 'static Fisher-free minp', 'static maxnorm', 'rolling-gated CSI', 'rolling-gated fused',
                           'rolling-ungated CSI', 'rolling-ungated fused', 'process']}
    val_post = {k: [] for k in val}
    val5 = {k: [] for k in val}
    heat_b05 = np.zeros((len(NA_L), len(KAP_L), len(seeds))); heat_csi = np.zeros_like(heat_b05)
    heat_kb = np.zeros((len(B_L), len(KAP_L), len(seeds)))
    cls = {}
    cap_res = np.zeros((len(CAP_L), len(seeds), 2)); age_res = np.zeros((len(AGE_L), len(seeds), 2))
    snr_res = {}
    for si, sd in enumerate(seeds):
        S = build2(sd); R = S['roll']['gated']; Ru = S['roll']['ungated']; SD = S['static_det']
        sc_s = S['sc']['static']; sp = S['sp_leg']
        for tgt, (lo, hi), a in [(val, (WT0, WT1), 0.01), (val_post, (WP0, WP1), 0.01), (val5, (WT0, WT1), 0.05)]:
            st = SD.alarm(sc_s[lo:hi], sp[lo:hi], a)
            tgt['static CSI'].append(st['csi']); tgt['static Fisher-free minp'].append(st['minp']); tgt['static maxnorm'].append(st['maxnorm'])
            g = R.fpr(a, lo, hi); u = Ru.fpr(a, lo, hi)
            tgt['rolling-gated CSI'].append(g['csi']); tgt['rolling-gated fused'].append(g['fused'])
            tgt['rolling-ungated CSI'].append(u['csi']); tgt['rolling-ungated fused'].append(u['fused'])
            tgt['process'].append(g['proc'])
        # attack classes (gated rolling vs static maxnorm)
        sps = {b: att_proc(S, 'forge', b=b) for b in B_L}
        spn = att_proc(S, 'naive'); spr = att_proc(S, 'replay')
        scn = att_csi(S, 'own'); scr = att_csi(S, 'replay'); scm = att_csi(S, 'mimic', Na=4, kappa=0.05)
        scn_static = win_mean(pt_score(own_channel(S['w'], PA_DEFAULT, np.arange(*TEST), S['rng']), S['tr']['static'][np.arange(*TEST)]))
        entries = {'Naive spoof': (scn, spn), 'Replay': (scr, spr), 'Forgery, own channel (b=0.2)': (scn, sps[0.2]),
                   'Adaptive Na=4 k=0.05 b=0.2': (scm, sps[0.2]), 'Adaptive Na=4 k=0.05 b=0.05': (scm, sps[0.05])}
        for n, (c_, p_) in entries.items():
            d = R.detect(c_, p_)
            cls.setdefault(n, {'csi': [], 'proc': [], 'fused': [], 'orr': []})
            for k in d: cls[n][k].append(d[k])
        # evasion maps
        for ni, Na in enumerate(NA_L):
            for ki, kap in enumerate(KAP_L):
                scx = att_csi(S, 'mimic', Na=Na, kappa=kap)
                heat_csi[ni, ki, si] = R.detect(scx, np.zeros_like(scx))['csi']
                heat_b05[ni, ki, si] = R.detect(scx, sps[0.05])['fused']
                if Na == 4:
                    for bi, b in enumerate(B_L):
                        heat_kb[bi, ki, si] = R.detect(scx, sps[b])['fused']
        for ci, cap in enumerate(CAP_L):
            scx = att_csi(S, 'mimic', Na=4, kappa=0.02, cap_db=cap)
            cap_res[ci, si] = [R.detect(scx, np.zeros_like(scx))['csi'], R.detect(scx, sps[0.05])['fused']]
        for ai, age in enumerate(AGE_L):
            scx = att_csi(S, 'mimic', Na=4, kappa=0.02, age=age)
            age_res[ai, si] = [R.detect(scx, np.zeros_like(scx))['csi'], R.detect(scx, sps[0.05])['fused']]
        print(f'seed {sd} {time.time() - t00:.0f}s', flush=True)
    # SNR ablation
    for snr in [10, 20, 30]:
        rr = []
        for sd in seeds[:3]:
            S = build2(sd, snr_db=snr); R = S['roll']['gated']
            sp05 = att_proc(S, 'forge', b=0.05)
            scx = att_csi(S, 'mimic', Na=4, kappa=0.05)
            d = R.detect(scx, sp05)
            f = R.fpr(0.01, WT0, WT1)
            rr.append([R.detect(scx, np.zeros_like(scx))['csi'], d['fused'], f['fused']])
        snr_res[snr] = np.mean(rr, axis=0).tolist()
    print('done', time.time() - t00)

    m = lambda v: [float(np.mean(v)), float(np.std(v))]
    res = {
        'fpr_alpha0.01_stationary': {k: m(v) for k, v in val.items()},
        'fpr_alpha0.05_stationary': {k: m(v) for k, v in val5.items()},
        'fpr_alpha0.01_post_shift': {k: m(v) for k, v in val_post.items()},
        'attack_classes_rolling_gated': {n: {k: m(v) for k, v in d.items()} for n, d in cls.items()},
        'NA': NA_L, 'KAPPA': KAP_L, 'B': B_L,
        'heat_csi_only': heat_csi.mean(2).tolist(), 'heat_fused_b0.05': heat_b05.mean(2).tolist(), 'heat_fused_Na4_vs_b': heat_kb.mean(2).tolist(),
        'cap_ablation_Na4_k0.02': {str(c): {'csi_only': float(cap_res[i, :, 0].mean()), 'fused_b0.05': float(cap_res[i, :, 1].mean())} for i, c in enumerate(CAP_L)},
        'knowledge_age_Na4_k0.02': {str(a): {'csi_only': float(age_res[i, :, 0].mean()), 'fused_b0.05': float(age_res[i, :, 1].mean())} for i, a in enumerate(AGE_L)},
        'snr_ablation_k0.05_b0.05': {str(k): dict(csi_only=v[0], fused=v[1], fused_fpr=v[2]) for k, v in snr_res.items()},
    }
    json.dump(res, open(f'{OUT}/results_v2.json', 'w'), indent=1)

    # figures
    plt.rcParams.update({'font.size': 9})
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    for a, M, ylab, ylabs, ttl in [
        (ax[0], heat_csi.mean(2), 'Attacker antennas', NA_L, 'CSI-only detection (rolling calibration)'),
        (ax[1], heat_b05.mean(2), 'Attacker antennas', NA_L, 'Fused detection, payload b=0.05 bar'),
        (ax[2], heat_kb.mean(2), 'Payload bias b (bar)', B_L, 'Fused detection, Na=4')]:
        im = a.imshow(M, vmin=0, vmax=1, cmap='viridis', aspect='auto')
        a.set_xticks(range(len(KAP_L))); a.set_xticklabels(KAP_L); a.set_yticks(range(len(ylabs))); a.set_yticklabels(ylabs)
        a.set_xlabel('Attacker channel-knowledge error (kappa)'); a.set_ylabel(ylab); a.set_title(ttl, fontsize=9)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                a.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', color='w' if M[i, j] < 0.6 else 'k', fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.02)
    plt.savefig(f'{OUT}/fig4_evasion_maps_v2.png', dpi=160, bbox_inches='tight'); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    names = list(val.keys())
    xs = np.arange(len(names))
    ax[0].bar(xs - 0.2, [np.mean(val[k]) for k in names], 0.4, label='stationary test')
    ax[0].bar(xs + 0.2, [np.mean(val_post[k]) for k in names], 0.4, label='after environment shift')
    ax[0].axhline(0.01, color='k', ls='--', lw=1)
    ax[0].set_xticks(xs); ax[0].set_xticklabels([n.replace(' ', '\n', 1) for n in names], fontsize=6)
    ax[0].set_ylabel('empirical FPR (target 0.01)'); ax[0].legend(fontsize=7); ax[0].set_title('Calibration validity')
    ax[0].set_yscale('symlog', linthresh=0.01)
    ax[1].plot(CAP_L[:-1], cap_res[:-1, :, 0].mean(1), 'o-', label='CSI-only')
    ax[1].plot(CAP_L[:-1], cap_res[:-1, :, 1].mean(1), 's-', label='fused (b=0.05)')
    ax[1].set_xlabel('attacker power cap (dB over nominal)'); ax[1].set_ylabel('detection prob.'); ax[1].set_title('Power-cap ablation (Na=4, kappa=0.02)'); ax[1].legend()
    plt.tight_layout(); plt.savefig(f'{OUT}/fig5_validity_cap_v2.png', dpi=160); plt.close()
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    run()
