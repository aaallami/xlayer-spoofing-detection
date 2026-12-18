# ---------------- Part A3: does anything beyond RSSI survive across days? ----------------
# (1) weighted RSSI + amplitude-shape fusion; (2) a drift-robust, location-discriminative subspace learned on SOME points and tested on UNSEEN points.
# Requires the variables from the cells above (meta_tr/meta_te, H_tr/H_te, MASK, LABELS, idx_tr/idx_te, blocks, auc).
from scipy.linalg import eigh

def _shape(H, mask):
    L = 20*np.log10(np.abs(H[:, mask]).astype(np.float32) + 1e-3); return L - L.mean(1, keepdims=True)
SH_tr, SH_te = _shape(H_tr, MASK), _shape(H_te, MASK)
RS_tr, RS_te = meta_tr.rssi.values.astype(np.float32), meta_te.rssi.values.astype(np.float32)

def _pairs(b, s1, s2, ne, eval_labels):
    """AUC of Bob vs every other eval point, same-day (day-1 second half) and cross-day (day 2), on 5-packet windows."""
    ib = idx_tr[b]; wb1 = blocks(s1[ib[ne:]]); wb2 = blocks(s2[idx_te[b]]); same, cross = [], []
    for m in eval_labels:
        if m == b: continue
        im = idx_tr[m]
        same.append(auc(wb1, blocks(s1[im[int(.5*len(im)):]]))); cross.append(auc(wb2, blocks(s2[idx_te[m]])))
    return same, cross

def _summ(same, cross):
    same, cross = np.array(same), np.array(cross)
    return {'AUC same-day (median)': np.nanmedian(same), 'AUC cross-day (median)': np.nanmedian(cross),
            'cross-day pairs AUC>0.9': (cross > .9).mean(), 'cross-day pairs AUC<0.5': (cross < .5).mean(), 'pairs': len(cross)}

# ---- (1) weighted fusion: score = w * RSSI_z2 + (1-w) * shape_z2 (both are mean squared z-scores, comparable scale) ----
WS = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]; acc = {w: ([], []) for w in WS}
for b in LABELS:
    ib = idx_tr[b]; ne = int(.5*len(ib)); e = ib[:ne]
    mu_s, sd_s = SH_tr[e].mean(0), SH_tr[e].std(0) + 1e-3; mu_r, sd_r = RS_tr[e].mean(), RS_tr[e].std() + 1e-3
    ds1, ds2 = np.mean(((SH_tr - mu_s)/sd_s)**2, 1), np.mean(((SH_te - mu_s)/sd_s)**2, 1)
    dr1, dr2 = ((RS_tr - mu_r)/sd_r)**2, ((RS_te - mu_r)/sd_r)**2
    for w in WS:
        s, c = _pairs(b, w*dr1 + (1-w)*ds1, w*dr2 + (1-w)*ds2, ne, LABELS); acc[w][0].extend(s); acc[w][1].extend(c)
A3F = pd.DataFrame({f'w_RSSI={w:g}': _summ(*acc[w]) for w in WS}).T
print('(1) Weighted RSSI + amplitude-shape fusion (all pairs):'); display(A3F.round(3))

# ---- (2) drift-robust subspace learned on one half of the points, evaluated on the other half (and vice versa) ----
def fit_subspace(P, k_max=30):
    g = {(p, d): X[(meta.label.values == p)] for p in P for d, (X, meta) in enumerate([(SH_tr, meta_tr), (SH_te, meta_te)])}
    mu = {key: v.mean(0) for key, v in g.items()}
    Sn = sum(np.cov(v.T)*len(v) for v in g.values())/sum(len(v) for v in g.values())               # within (point, day): packet noise
    Sd = np.cov(np.stack([mu[(p, 1)] - mu[(p, 0)] for p in P]).T)                                   # day-to-day shift of the point means
    Sb = np.cov(np.stack([(mu[(p, 0)] + mu[(p, 1)])/2 for p in P]).T)                               # between-location spread
    N = Sn + Sd; N = N + 1e-3*np.trace(N)/N.shape[0]*np.eye(N.shape[0])
    ev, V = eigh(Sb, N); return V[:, ::-1][:, :k_max], ev[::-1][:k_max]                             # generalized eigenvectors, best first
rng_ = np.random.default_rng(0); perm = list(rng_.permutation(LABELS)); folds = [perm[:len(perm)//2], perm[len(perm)//2:]]
KS = [3, 5, 10, 20]; rows2 = {}; acc_r = ([], []); acc_k = {k: ([], []) for k in KS}; acc_kr = ([], [])
for fit_set, test_set in [(folds[0], folds[1]), (folds[1], folds[0])]:
    V, ev = fit_subspace(fit_set); gm = SH_tr.mean(0)
    for b in test_set:
        ib = idx_tr[b]; ne = int(.5*len(ib)); e = ib[:ne]
        mu_r, sd_r = RS_tr[e].mean(), RS_tr[e].std() + 1e-3
        dr1, dr2 = ((RS_tr - mu_r)/sd_r)**2, ((RS_te - mu_r)/sd_r)**2
        s, c = _pairs(b, dr1, dr2, ne, test_set); acc_r[0].extend(s); acc_r[1].extend(c)
        for k in KS:
            Z1, Z2 = (SH_tr - gm) @ V[:, :k], (SH_te - gm) @ V[:, :k]; mz = Z1[e].mean(0)
            d1, d2 = np.mean((Z1 - mz)**2, 1), np.mean((Z2 - mz)**2, 1)
            s, c = _pairs(b, d1, d2, ne, test_set); acc_k[k][0].extend(s); acc_k[k][1].extend(c)
            if k == 10:
                s, c = _pairs(b, .5*d1 + .5*dr1, .5*d2 + .5*dr2, ne, test_set); acc_kr[0].extend(s); acc_kr[1].extend(c)
rows2['RSSI only (same held-out pairs)'] = _summ(*acc_r)
for k in KS: rows2[f'drift-robust subspace, k={k}'] = _summ(*acc_k[k])
rows2['subspace k=10 + RSSI (50/50)'] = _summ(*acc_kr)
A3 = pd.DataFrame(rows2).T
print('\n(2) Subspace learned on other points (never saw the evaluated points); pairs only among held-out points:'); display(A3.round(3))
print('\nReading: the subspace design uses day-2 drift statistics from the FIT points (a second enrolment session), so it is an optimistic upper bound for what a drift-aware '
      'detector could do. If it does NOT beat RSSI-only on unseen points, nothing beyond RSSI survives the day-to-day drift in this dataset. '
      'If it clearly beats RSSI, fine structure survives and the right fix is drift-aware features, not complex-phase CSI.')
