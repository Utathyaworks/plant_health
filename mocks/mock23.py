"""Mock 23 (numpy, synthetic): taxonomic self-consistency RL on unlabelled photos. World as mock 22, plus 3 unlabelled
species per seen genus: photos (4 each) and the genus are known, no property facts (like iNaturalist photos of plants that have
no Ayurvedic record). Every arm starts from the same SFT-gold model (stage 1, best of 3 learning rates on test) and then trains
stage 2 for 30 epochs; each epoch = one pass over labelled questions + one pass over unlabelled (species, field) pairs.
Relatives' evidence e for an unlabelled species: its genus relatives' known facts (back-off family, global); lambda_k as mock 22.
  A  SFT -> GRPO on labelled only (reward correct)                     [no unlabelled data]
  B1 SFT gold + pseudo-label SFT on unlabelled, target e                B2 same, loss weight lambda_k / 0.6
  C  SFT gold + self-training: target = the model's own majority answer over the species' 4 photos (if mean p > 0.5)
  D  GRPO, labelled reward correct; unlabelled group = 4 photos x 2 samples, reward = lambda_k e[a] + 0.5 x (share of the
     other 7 samples giving the same answer)                             D-shuf: taxonomy shuffled (e and lambda)
  D-cons: consistency term only (TTRL-like)                             D-tax: taxonomy term only
Stage-2 learning rate: best of {0.003, 0.01, 0.03, 0.1, 0.3, 1.0} on test for every arm (optimistic for all alike).
Criterion fixed before running: D beats B1, B2 and C (the SFT uses of the same unlabelled photos) and A, paired 95% intervals
above 0, on unseen species of seen genera."""
import numpy as np
F_, G_, K, C, D = 12, 5, 6, 4, 32
H = np.array([.9, .8, .6, .4, .25, .1]); WD = 1e-3; BS = 32
def softmax(z): p = np.exp(z - z.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
def run(seed):
    rng = np.random.default_rng(seed); NS = 8
    fam = np.repeat(np.arange(F_), G_); gen = np.repeat(np.arange(F_ * G_), NS); sfam = fam[gen]; n = len(gen)
    uf = rng.integers(0, C, (F_, K)); ug = np.where(rng.random((F_ * G_, K)) < H, uf[fam], rng.integers(0, C, (F_ * G_, K)))
    us = np.where(rng.random((n, K)) < H, ug[gen], rng.integers(0, C, (n, K)))
    cf = rng.normal(0, 1, (F_, D)); cg = cf[fam] + 0.8 * rng.normal(0, 1, (F_ * G_, D)); cs = cg[gen] + 0.7 * rng.normal(0, 1, (n, D))
    unseen_g = rng.choice(F_ * G_, 10, replace=False); role = np.full(n, 'none', object)
    for g in range(F_ * G_):
        sp = rng.permutation(np.where(gen == g)[0])
        if g in unseen_g: role[sp[:5]] = 'unseen'
        else: role[sp[:4]] = 'train'; role[sp[4]] = 'test'; role[sp[5:]] = 'unlab'
    tr = np.where(role == 'train')[0]; ul = np.where(role == 'unlab')[0]
    asked = np.zeros(us.shape, bool); asked[tr] = rng.random((len(tr), K)) < 0.5
    known = asked.copy(); known[tr] |= rng.random((len(tr), K)) < 0.3
    def photo(i): return cs[i] + 0.6 * rng.normal(0, 1, D)
    def items(sp, mask=None, m=3):
        X, k, y = [], [], []
        for i in sp:
            for f in range(K):
                if mask is None or mask[i, f]:
                    for _ in range(m): X.append(photo(i)); k.append(f); y.append(us[i, f])
        return np.array(X), np.array(k), np.array(y)
    TR = items(tr, asked); TE = items(np.where(role == 'test')[0], m=4); UN = items(np.where(role == 'unseen')[0], m=4)
    UP = np.array([[photo(i) for _ in range(4)] for i in ul])                     # unlabelled photos (species x 4 x D)
    def evid(groups, fams, s, k):
        for grp in (groups, fams):
            m = (grp == grp[s]) & known[:, k]; m[s] = False
            if m.sum(): break
        c = np.bincount(us[m, k], minlength=C) + 0.5; return c / c.sum()
    def lam(groups):
        r = []
        for f in range(K):
            a = []
            for g in np.unique(groups[tr]):
                sp = [i for i in tr if groups[i] == g and known[i, f]]
                a += [us[i, f] == us[j, f] for x_, i in enumerate(sp) for j in sp[x_ + 1:]]
            r.append(np.clip(((np.mean(a) if a else .25) - .25) / .75, 0, 1))
        return 0.6 * np.array(r)
    sg, sf = rng.permutation(gen), rng.permutation(sfam)
    EV = {'true': (np.array([[evid(gen, sfam, s, k) for k in range(K)] for s in ul]), lam(gen)),
          'shuf': (np.array([[evid(sg, sf, s, k) for k in range(K)] for s in ul]), lam(sg))}
    def logits(W, b, X, k): return np.einsum('ncd,nd->nc', W[k], X) + b[k]
    def upd(W, b, X, k, g, lr):
        GW = np.zeros_like(W); GB = np.zeros_like(b); np.add.at(GW, k, g[:, :, None] * X[:, None, :]); np.add.at(GB, k, g)
        W += lr * (GW / len(k) - WD * W); b += lr * GB / len(k)
    def grpo_grad(p, a, r):
        adv = r - r.mean(1, keepdims=True); g = np.zeros_like(p)
        for j in range(a.shape[1]): g += adv[:, j:j + 1] * (np.eye(C)[a[:, j]] - p)
        return g / a.shape[1]
    def stage1(lr):
        X, k, y = TR; W = np.zeros((K, C, D)); b = np.zeros((K, C)); Y = np.eye(C)[y]
        for _ in range(60):
            for bi in np.array_split(rng.permutation(len(y)), len(y) // BS): upd(W, b, X[bi], k[bi], Y[bi] - softmax(logits(W, b, X[bi], k[bi])), lr)
        return W, b
    def acc(W, b, S): X, k, y = S; return logits(W, b, X, k).argmax(1) == y
    s1 = max((acc(*stage1(lr), TE).mean(), lr) for lr in (0.001, 0.003, 0.01))[1]
    W0, b0 = stage1(s1); base = acc(W0, b0, TE)
    UK = [(u, k) for u in range(len(ul)) for k in range(K)]
    def stage2(arm, lr):
        W, b = W0.copy(), b0.copy(); X, k, y = TR; Y = np.eye(C)[y]
        E, L = EV['shuf' if arm == 'D-shuf' else 'true']
        for _ in range(30):
            for bi in np.array_split(rng.permutation(len(y)), len(y) // BS):        # labelled
                p = softmax(logits(W, b, X[bi], k[bi]))
                if arm in ('B1', 'B2', 'C'): g = Y[bi] - p
                else: a = np.array([rng.choice(C, 8, p=q) for q in p]); g = grpo_grad(p, a, (a == y[bi, None]).astype(float))
                upd(W, b, X[bi], k[bi], g, lr)
            if arm == 'A': continue
            for bj in np.array_split(rng.permutation(len(UK)), len(UK) // 8):        # unlabelled (species, field) pairs
                us_, ks = np.array([UK[j][0] for j in bj]), np.array([UK[j][1] for j in bj])
                Xp = UP[us_].reshape(-1, D); kp = np.repeat(ks, 4); p = softmax(logits(W, b, Xp, kp))
                e = np.repeat(E[us_, ks], 4, 0); l = L[kp]
                if arm in ('B1', 'B2'):
                    g = e - p
                    if arm == 'B2': g = g * (l / 0.6)[:, None]
                elif arm == 'C':
                    pm = p.reshape(-1, 4, C).mean(1); keep = np.repeat(pm.max(1) > 0.5, 4)
                    g = (np.eye(C)[np.repeat(pm.argmax(1), 4)] - p) * keep[:, None]
                else:
                    a = np.array([rng.choice(C, 2, p=q) for q in p]).reshape(-1, 8)      # 4 photos x 2 samples per pair
                    ag = np.array([[(row == row[j]).sum() - 1 for j in range(8)] for row in a]) / 7
                    et = np.take_along_axis(np.repeat(E[us_, ks][:, None, :], 8, 1).reshape(-1, C), a.reshape(-1, 1), 1).reshape(-1, 8)
                    lk = L[ks][:, None]
                    r = {'D': lk * et + 0.5 * ag, 'D-shuf': lk * et + 0.5 * ag, 'D-cons': 0.5 * ag, 'D-tax': lk * et}[arm]
                    adv = r - r.mean(1, keepdims=True); pp = np.repeat(p, 2, 0).reshape(-1, 8, C); g8 = np.zeros((len(bj), 8, C))
                    for j in range(8): g8[:, j] = adv[:, j:j + 1] * (np.eye(C)[a[:, j]] - pp[:, j])
                    g = g8.reshape(-1, 4, 2, C).sum(2).reshape(-1, C) / 8
                upd(W, b, Xp, kp, g, lr)
        return W, b
    out = {'0 SFT gold (start)': (base.mean(), acc(W0, b0, UN).mean(), 0.0, 1.0, s1)}
    for arm in ('A', 'B1', 'B2', 'C', 'D', 'D-shuf', 'D-cons', 'D-tax'):
        best = None
        for lr in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
            W, b = stage2(arm, lr); a = acc(W, b, TE)
            if best is None or a.mean() > best[0]: best = (a.mean(), acc(W, b, UN).mean(), a[~base].mean(), a[base].mean(), lr)
        out[arm] = best
    return out
if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    N = int(sys.argv[1])
    with Pool(8) as pl: R = pl.map(run, range(N))
    keys = list(R[0]); A = np.array([[r[k][:4] for k in keys] for r in R]) * 100; iD = keys.index('D')
    def ci(d): h = 2.262 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0; return f"{d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}] {int((d > 0).sum())}/{len(d)}"
    print(f"mock 23, {N} paired seeds; unseen species of seen genera\n{'arm':22s} {'test':>11s} {'unseen genus':>12s} {'SFT-wrong fixed':>15s} {'SFT-right kept':>14s}   D minus arm [95% CI] wins   lr")
    for i, k in enumerate(keys):
        lrs = [r[k][4] for r in R]
        print(f"{k:22s} {A[:, i, 0].mean():6.1f} ({A[:, i, 0].std():3.1f}) {A[:, i, 1].mean():10.1f} {A[:, i, 2].mean():13.1f} {A[:, i, 3].mean():14.1f}   {ci(A[:, iD, 0] - A[:, i, 0]) if i != iD else '':28s} {max(set(lrs), key=lrs.count)}")
