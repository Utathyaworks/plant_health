"""Mock 25 (numpy): recognise-then-recall (R2R) fine-tuning vs SFT. Tree world of mock 24 (12 fam x 5 gen x 5 sp,
6 attributes h = .9 .8 .6 .4 .25 .1, 10 unseen genera). Diagnosis behind it: true-genus prior = 49.8 vs SFT 40.9.
R2R: the model learns group recognition p(g|x) (genus) and p(f|x) (family) from training photos; the attribute answer is
recalled through the group: p_grp(a|x) = sum_g p(g|x) T_g(a), T_g = group's facts in training data (+0.5 smoothing);
backed off to family through p(seen genus|x) mass. Final p = (1 - alpha_k) p_sft + alpha_k p_grp,
alpha_k = clip(rho_k) from training facts only (LOO agreement within genus, chance-corrected), fixed before running.
Arms: 1 SFT gold | 2 shrinkage FT fixed l=0.3 | 3 retrieval: 10 nearest training photos vote their entities' known facts |
4 R2R | 5 R2R only (alpha = 1) | 6 R2R shuffled taxonomy | 7 R2R latent groups (k-means on training photos: 50 / 12 clusters, no taxonomy)
All learned parts: linear softmax, 60 epochs, batch 32, WD 1e-3, best lr on TEST for every arm alike.
Criterion fixed before running: arm 4 beats arm 1 by >= 3 points and beats arm 3 (paired 95% CI above 0); arm 6 does not beat arm 1."""
import numpy as np, mock24 as M
K, C, D = 6, 4, 32; LR = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0); EP, BS, WD = 60, 32, 1e-3

def softmax_train(X, y, ncls, lr, rng, Q=None, heads=None):
    n = len(X); H = 1 if heads is None else heads.max() + 1; h = np.zeros(n, int) if heads is None else heads
    W = np.zeros((H, ncls, D)); b = np.zeros((H, ncls)); Y = np.eye(ncls)[y] if Q is None else Q
    for ep in range(EP):
        for bi in np.array_split(rng.permutation(n), max(1, n // BS)):
            z = np.einsum('ncd,nd->nc', W[h[bi]], X[bi]) + b[h[bi]]; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            g = Y[bi] - p; GW = np.zeros_like(W); GB = np.zeros_like(b)
            np.add.at(GW, h[bi], g[:, :, None] * X[bi][:, None, :]); np.add.at(GB, h[bi], g)
            W += lr * (GW / len(bi) - WD * W); b += lr * GB / len(bi)
    def pred(Xt, ht=None):
        ht = np.zeros(len(Xt), int) if ht is None else ht
        z = np.einsum('ncd,nd->nc', W[ht], Xt) + b[ht]; p = np.exp(z - z.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
    return pred

def kmeans(X, k, rng, it=30):
    c = X[rng.choice(len(X), k, replace=False)]
    for _ in range(it):
        a = ((X[:, None] - c[None]) ** 2).sum(2).argmin(1)
        c = np.array([X[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
    return a, c

def run(seed):
    rng = np.random.default_rng(seed); us, cs, role, G = M.world_tree(rng); gen, fam = G[1], G[2]
    N = len(us); tr = np.where(role == 'train')[0]; te = np.where(role == 'test')[0]
    asked = np.zeros(us.shape, bool); asked[tr] = rng.random((len(tr), K)) < 0.5
    known = asked.copy(); known[tr] |= rng.random((len(tr), K)) < 0.3
    def items(sp, mask=None, n=3):
        X, k, y, s = [], [], [], []
        for i in sp:
            for f in range(K):
                if mask is not None and not mask[i, f]: continue
                for _ in range(n): X.append(cs[i] + 0.6 * rng.normal(0, 1, D)); k.append(f); y.append(us[i, f]); s.append(i)
        return np.array(X), np.array(k), np.array(y), np.array(s)
    TR = items(tr, asked); TE = items(te, n=4)
    seen_g = np.isin(gen[TE[3]], gen[tr])
    # recognition photos: every training entity, 3 photos (same photos budget as one attribute)
    RX = np.array([cs[i] + 0.6 * rng.normal(0, 1, D) for i in tr for _ in range(3)]); RE = np.repeat(tr, 3)
    def table(grp):  # group -> attribute distribution from known training facts
        T = {}
        for g in np.unique(grp[tr]):
            m = np.isin(np.arange(N), tr) & (grp == g)
            T[g] = np.stack([(np.bincount(us[m & known[:, k], k], minlength=C) + 0.5) / ((m & known[:, k]).sum() + 2) for k in range(K)])
        return T
    def rho(grp):
        r = []
        for k in range(K):
            a = []
            for g in np.unique(grp[tr]):
                sp = [i for i in tr if grp[i] == g and known[i, k]]
                a += [us[i, k] == us[j, k] for x_, i in enumerate(sp) for j in sp[x_ + 1:]]
            r.append(np.clip((np.mean(a) - 0.25) / 0.75, 0, 1) if a else 0)
        return np.array(r)
    def r2r(g_lab, f_lab, lr):  # g_lab/f_lab: labels per entity (arrays over N)
        gs = np.unique(g_lab[tr]); fs = np.unique(f_lab[tr]); gi = {g: j for j, g in enumerate(gs)}; fi = {f: j for j, f in enumerate(fs)}
        pg = softmax_train(RX, np.array([gi[g_lab[e]] for e in RE]), len(gs), lr, rng)
        pf = softmax_train(RX, np.array([fi[f_lab[e]] for e in RE]), len(fs), lr, rng)
        Tg, Tf = table(g_lab), table(f_lab); TG = np.stack([Tg[g] for g in gs]); TF = np.stack([Tf[f] for f in fs])
        X, k = TE[0], TE[1]; PG, PF = pg(X), pf(X)
        conf = PG.max(1, keepdims=True)  # back off to family when genus recognition is unsure
        pgk = np.einsum('ng,ngc->nc', PG, TG[:, k, :].transpose(1, 0, 2)); pfk = np.einsum('nf,nfc->nc', PF, TF[:, k, :].transpose(1, 0, 2))
        return conf * pgk + (1 - conf) * pfk
    out = {}
    def score(P): a = P.argmax(1) == TE[2]; return (a.mean(), a[seen_g].mean(), a[~seen_g].mean())
    # 1 SFT and 2 shrinkage
    best = {}
    E = np.array([M_prior(gen, fam, known, us, s, k) for s, k in zip(TR[3], TR[1])])
    for name, l in (('1 SFT gold', 0.0), ('2 shrinkage FT l=0.3', 0.3)):
        Y = np.eye(C)[TR[2]]; Q = (1 - l) * Y + l * E; bp = None
        for lr in LR:
            P = softmax_train(TR[0], TR[2], C, lr, rng, Q=Q, heads=TR[1])(TE[0], TE[1]); s = score(P)
            if bp is None or s[0] > bp[0][0]: bp = (s, P)
        out[name] = bp[0]; best[name] = bp[1]
    # 3 retrieval
    TRP = RX; d = ((TE[0][:, None] - TRP[None]) ** 2).sum(2); nb = RE[np.argsort(d, 1)[:, :10]]
    P = np.zeros((len(TE[0]), C))
    for i in range(len(P)):
        k = TE[1][i]; v = [us[e, k] for e in nb[i] if known[e, k]]; P[i] = np.bincount(v, minlength=C) + 1e-3 * rng.random(C)
    out['3 retrieval (10-NN facts)'] = score(P)
    al = rho(gen)[TE[1]][:, None]; perm = rng.permutation(N)
    ca, _ = kmeans(RX, 50, rng); lab_g = np.full(N, -1); lab_g[tr] = [np.bincount(ca[RE == e]).argmax() for e in tr]
    cf, _ = kmeans(RX, 12, rng); lab_f = np.full(N, -1); lab_f[tr] = [np.bincount(cf[RE == e]).argmax() for e in tr]
    al_lat = rho(lab_g)[TE[1]][:, None]; al_sh = rho(gen[perm])[TE[1]][:, None]
    for name, gl, fl, a in (('4 R2R', gen, fam, al), ('5 R2R only (alpha=1)', gen, fam, 1.0),
                            ('6 R2R shuffled taxonomy', gen[perm], fam[perm], al_sh), ('7 R2R latent groups (k-means)', lab_g, lab_f, al_lat)):
        bp = None
        for lr in LR:
            s = score((1 - a) * best['1 SFT gold'] + a * r2r(gl, fl, lr))
            if bp is None or s[0] > bp[0]: bp = s
        out[name] = bp
    return out, rho(gen)

def M_prior(gen, fam, known, us, s, k):
    for grp in (gen, fam):
        m = (grp == grp[s]) & known[:, k]; m[s] = False
        if m.sum(): break
    else: m = known[:, k].copy(); m[s] = False
    c = np.bincount(us[m, k], minlength=C) + 0.5; return c / c.sum()

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    n = int(sys.argv[1])
    with Pool(8) as pl: R = pl.map(run, range(n))
    keys = list(R[0][0]); A = np.array([[r[0][k] for k in keys] for r in R]) * 100
    T = {10: 2.262, 20: 2.093}.get(n, 2.0)
    def ci(d): h = T * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}]"
    print(f"mock 25, {n} paired seeds. alpha_k (rho) {np.mean([r[1] for r in R], 0).round(2)}")
    i4 = keys.index('4 R2R')
    print(f"{'arm':32s} {'test':>6s} {'seen genus':>11s} {'unseen genus':>13s}   arm4 minus arm")
    for i, k in enumerate(keys):
        print(f"{k:32s} {A[:, i, 0].mean():6.1f} {A[:, i, 1].mean():11.1f} {A[:, i, 2].mean():13.1f}   {ci(A[:, i4, 0] - A[:, i, 0]) if i != i4 else ''}")
