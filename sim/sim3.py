import numpy as np, json, math, time
from sim2 import *
import matplotlib.pyplot as plt

SIGU = math.sqrt(1.5) * SIG_P        # per-packet process residual std (bar) = "1 sigma" unit for b
BS = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]


def H_path(w, P, ts):
    dl = np.linalg.norm(P - w.G, axis=1); th = np.arctan2(P[:, 1], P[:, 0])
    st = np.exp(1j * np.pi * np.arange(NR)[None, :] * np.cos(th)[:, None])
    ph = np.exp(-2j * np.pi * (FC + FREQ)[None, :] * dl[:, None] / C)
    Alos = 0.7 * st[:, :, None] * ph[:, None, :]
    Lk = np.linalg.norm(P[:, None, :] - w.scat[None], axis=2) + np.linalg.norm(w.scat - w.G, axis=1)[None]
    thk = np.arctan2(w.scat[:, 1], w.scat[:, 0])
    sk = np.exp(1j * np.pi * np.arange(NR)[None, :] * np.cos(thk)[:, None])
    phk = np.exp(-2j * np.pi * (FC + FREQ)[None, None, :] * Lk[:, :, None] / C)
    A = (dl[:, None] / Lk)[:, :, None, None] * sk[None, :, :, None] * phk[:, :, None, :]
    return Alos + np.einsum('nk,nkrs->nrs', w.amp[ts], A)


def b_star(bs_sigma, det, tau=0.10):
    """largest b (sigma units) with detection <= tau (linear interpolation)."""
    det = np.asarray(det)
    for i in range(len(det)):
        if det[i] > tau:
            if i == 0: return 0.0
            x0, x1, y0, y1 = bs_sigma[i - 1], bs_sigma[i], det[i - 1], det[i]
            return float(x0 + (tau - y0) * (x1 - x0) / max(y1 - y0, 1e-9))
    return float(bs_sigma[-1])


def seq_thr(scores, start, M=M_ROLL, alpha=ALPHA):
    """rolling conformal thresholds with alarmed windows excluded from the history."""
    acc = list(scores[start:start + 100]); thr = np.full(len(scores), np.nan)
    for k in range(start + 100, len(scores)):
        thr[k] = conf_thr(np.array(acc[-M:]), alpha)
        if scores[k] <= thr[k]: acc.append(scores[k])
    return thr, acc


def poison_run(S, mode, q, d_end, creep, rng, t0=5000, N=3000, strike=200, eta=0.01, gate=3.0):
    w, U, tmpl0 = S['w'], S['U'], S['tmpl0']
    t1 = t0 + N; ts = np.arange(t0, t1 + strike)
    d = np.minimum(0.006 + (d_end - 0.006) * (ts - t0) / N, d_end) if creep else np.full(len(ts), d_end)
    P = POS[None] + np.stack([d, np.zeros_like(d)], 1)
    Ua = feats(w.rx(H_path(w, P, ts), rng))
    mask = rng.random(len(ts)) < q
    mask[ts >= t1] = True
    Um = U[:t1 + strike].copy()
    Um[t0:] = np.where(mask[:, None, None], Ua, U[t0:t1 + strike])
    # template loop up to t1
    t = tmpl0.copy(); ema = np.mean(np.sum(np.abs(U[:ENR[1]] - tmpl0[None]) ** 2, axis=1))
    sc = np.empty(t1)
    adapt = mode != 'static'
    for k in range(t1):
        s = np.mean(np.sum(np.abs(Um[k] - t) ** 2, axis=0)); sc[k] = s
        if adapt and (mode == 'ungated' or s < gate * ema):
            t = (1 - eta) * t + eta * Um[k]; ema = 0.99 * ema + 0.01 * s
    ws = win_mean(sc)
    thr, acc = seq_thr(ws, W0)
    th = conf_thr(np.array(acc[-M_ROLL:]), ALPHA)
    def score_frozen(F):
        return win_mean(np.mean(np.sum(np.abs(F - t[None]) ** 2, axis=1), axis=1))
    det = float((score_frozen(Ua[N:]) > th).mean())
    col = float((score_frozen(U[t1:t1 + strike]) > th).mean())
    return det, col


def run3(seeds=(1, 2, 3, 4, 5)):
    t00 = time.time()
    # sanity: vectorised H matches World.H
    S0 = build2(1)
    Pt = np.array([POS, POS + [0, 30.0]]); tt = np.array([100, 2000])
    chk = H_path(S0['w'], Pt, tt); ref = np.stack([S0['w'].H(Pt[i], np.array([tt[i]]))[0] for i in range(2)])
    assert np.allclose(chk, ref), 'H_path mismatch'

    LAMF = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    prox_csi = np.zeros((len(LAMF), len(seeds))); prox_fused = np.zeros_like(prox_csi)
    insider = np.zeros((len(BS), len(seeds)))          # fused detection, genuine CSI
    proc_only = np.zeros_like(insider); mimic_perf = np.zeros_like(insider); mimic_cap = np.zeros_like(insider)
    bstar = {k: [] for k in ['process only', 'fused, insider (genuine CSI)', 'fused, Na=8 k=0 uncapped', 'fused, Na=8 k=0.05 cap 20dB']}
    pois = {}
    for si, sd in enumerate(seeds):
        S = build2(sd); R = S['roll']['gated']
        scL = S['sc']['gated'][WT0:WT1]
        sps = {b: att_proc(S, 'forge', b=b * SIGU) for b in BS}
        scp = att_csi(S, 'mimic', Na=8, kappa=0.0, cap_db=None)
        scq = att_csi(S, 'mimic', Na=8, kappa=0.05, cap_db=20.0)
        for bi, b in enumerate(BS):
            dd = R.detect(scL, sps[b]); insider[bi, si] = dd['fused']; proc_only[bi, si] = dd['proc']
            mimic_perf[bi, si] = R.detect(scp, sps[b])['fused']; mimic_cap[bi, si] = R.detect(scq, sps[b])['fused']
        bstar['process only'].append(b_star(BS, proc_only[:, si]))
        bstar['fused, insider (genuine CSI)'].append(b_star(BS, insider[:, si]))
        bstar['fused, Na=8 k=0 uncapped'].append(b_star(BS, mimic_perf[:, si]))
        bstar['fused, Na=8 k=0.05 cap 20dB'].append(b_star(BS, mimic_cap[:, si]))
        # proximity (sub-wavelength)
        for li, lf in enumerate(LAMF):
            pa = POS + np.array([lf * LAM, 0.0])
            scx = att_csi(S, 'own', pa=pa)
            prox_csi[li, si] = R.detect(scx, np.zeros_like(scx))['csi']
            prox_fused[li, si] = R.detect(scx, sps[1.5])['fused']
        # poisoning
        rng = np.random.default_rng(500 + sd)
        for mode in ['static', 'gated', 'ungated']:
            for d_end in [0.0625, 0.25, 1.0]:
                for creep, q in [(False, 0.5), (True, 0.2), (True, 0.5)]:
                    key = f'{mode}|d={d_end}|{"creep q=%.1f" % q if creep else "abrupt"}'
                    det, col = poison_run(S, mode, q, d_end, creep, rng)
                    pois.setdefault(key, []).append([det, col])
        print(f'seed {sd} {time.time() - t00:.0f}s', flush=True)

    m = lambda v: [float(np.mean(v)), float(np.std(v))]
    res = {
        'b_grid_sigma': BS,
        'b_star_sigma': {k: m(v) for k, v in bstar.items()},
        'fused_detect_vs_b': {'process only': proc_only.mean(1).tolist(), 'insider': insider.mean(1).tolist(),
                              'Na8_k0_uncapped': mimic_perf.mean(1).tolist(), 'Na8_k0.05_cap20': mimic_cap.mean(1).tolist()},
        'proximity': {'lambda_fractions': LAMF, 'lambda_m': LAM, 'csi_only': prox_csi.mean(1).tolist(), 'fused_b1.5sigma': prox_fused.mean(1).tolist()},
        'poisoning_strike_detection_and_collateral_fpr': {k: {'detect': m([x[0] for x in v]), 'collateral_fpr': m([x[1] for x in v])} for k, v in pois.items()},
    }
    json.dump(res, open(f'{OUT}/results_v3.json', 'w'), indent=1)

    plt.rcParams.update({'font.size': 9})
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].semilogx(LAMF, prox_csi.mean(1), 'o-', label='CSI-only'); ax[0].semilogx(LAMF, prox_fused.mean(1), 's-', label='fused, b=1.5 sigma')
    ax[0].axvline(0.1, color='r', ls=':'); ax[0].set_xlabel('attacker offset (wavelengths @2.4 GHz)'); ax[0].set_ylabel('detection prob.'); ax[0].set_title('Sub-wavelength proximity'); ax[0].legend(fontsize=7)
    for k, v in [('process only', proc_only), ('insider (genuine CSI)', insider), ('Na=8, k=0, uncapped', mimic_perf), ('Na=8, k=0.05, cap 20 dB', mimic_cap)]:
        ax[1].plot(BS, v.mean(1), 'o-', label=k)
    ax[1].axhline(0.1, color='k', ls=':'); ax[1].set_xlabel('payload bias b (sigma units)'); ax[1].set_ylabel('fused detection prob.'); ax[1].set_title('Evasion frontier b*'); ax[1].legend(fontsize=7)
    keys = ['static', 'gated', 'ungated']; ds = [0.0625, 0.25, 1.0]
    for ki, k in enumerate(keys):
        for vi, (lab, suf) in enumerate([('abrupt', 'abrupt'), ('creep q=0.2', 'creep q=0.2'), ('creep q=0.5', 'creep q=0.5')]):
            y = [np.mean([x[0] for x in pois[f'{k}|d={d}|{suf}']]) for d in ds]
            ax[2].plot(range(3), y, marker='o', ls=['-', '--', ':'][vi], color=['tab:blue', 'tab:orange', 'tab:red'][ki],
                       label=f'{k}, {lab}' if True else None)
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(['0.5 lambda', '2 lambda', '8 lambda']); ax[2].set_ylabel('strike detection (CSI-only)'); ax[2].set_title('Template poisoning (walk-away)'); ax[2].legend(fontsize=5, ncol=1)
    plt.tight_layout(); plt.savefig(f'{OUT}/fig6_insider_proximity_poisoning.png', dpi=160); plt.close()
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    run3()
