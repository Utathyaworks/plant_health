"""Mock 24 (numpy, synthetic): shrinkage fine-tuning (leave-one-out neighbour targets) vs SFT baselines, SFT only.
Two worlds, 6 attributes, 4 values each, inheritability h = .9 .8 .6 .4 .25 .1:
  tree   : 12 families x 5 genera x 5 species (as mock 22); 10 genera unseen (test only), 1 test species per seen genus.
  smooth : 300 entities with latent z in R^4 (no hierarchy). Attribute k = argmax(A_k z) w.p. h_k, else random. 20% entities test.
Photos x = entity centre + noise (D = 32); entity centre = family+genus+species offsets (tree) or P z + offset (smooth).
Training: each (training entity, attribute) asked w.p. 0.5, 3 photos. Known facts = asked + 30% more of training entities.
Neighbour prior e (leave-one-out: the entity's own facts never used):
  true graph : tree = genus mates (back-off family, then all); smooth = 5 nearest training entities in z.
  embed graph: 5 nearest training entities by mean training-photo feature (no hierarchy given; stand-in for model embeddings).
  shuffled   : true graph on permuted entities.
lambda_k = 0.6 * clip((LOO accuracy of prior on attribute k - 1/C) / (1 - 1/C), 0, 1), from training facts only.
Model: per-attribute linear softmax on the photo; 60 epochs, batch 32, SGD, WD 1e-3; every arm gets its best lr on TEST (same for all).
Arms: 1 SFT gold | 2 label smoothing (best of 0.1, 0.3) | 3 shrinkage FT, true graph | 4 shrinkage FT, fixed l = 0.3
      5 shrinkage FT, embed graph | 6 shrinkage FT, shuffled graph | 7 arm 3 without leave-one-out (own facts in prior)
Criterion fixed before running: arm 3 beats arms 1 and 2 on test entities in both worlds (paired 95% CI above 0),
arm 6 does not beat arm 1, and arm 5 beats arm 1."""
import numpy as np
K, C, D = 6, 4, 32
H = np.array([.9, .8, .6, .4, .25, .1]); LR = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0); EP, BS, WD = 60, 32, 1e-3

def world_tree(rng):
    F_, G_, S_ = 12, 5, 5
    fam = np.repeat(np.arange(F_), G_); gen = np.repeat(np.arange(F_ * G_), S_); sfam = fam[gen]
    uf = rng.integers(0, C, (F_, K))
    ug = np.where(rng.random((F_ * G_, K)) < H, uf[fam], rng.integers(0, C, (F_ * G_, K)))
    us = np.where(rng.random((len(gen), K)) < H, ug[gen], rng.integers(0, C, (len(gen), K)))
    cf = rng.normal(0, 1, (F_, D)); cg = cf[fam] + 0.8 * rng.normal(0, 1, (F_ * G_, D)); cs = cg[gen] + 0.7 * rng.normal(0, 1, (len(gen), D))
    unseen_g = rng.choice(F_ * G_, 10, replace=False); role = np.full(len(gen), 'train', object)
    for g in range(F_ * G_):
        sp = np.where(gen == g)[0]
        if g in unseen_g: role[sp] = 'test'
        else: role[rng.choice(sp)] = 'test'
    return us, cs, role, ('tree', gen, sfam)

def world_smooth(rng):
    N = 300; z = rng.normal(0, 1, (N, 4)); A = rng.normal(0, 1, (K, C, 4))
    base = np.einsum('kcd,nd->nkc', A, z).argmax(2)
    us = np.where(rng.random((N, K)) < H, base, rng.integers(0, C, (N, K)))
    P = rng.normal(0, 1, (D, 4)); cs = z @ P.T * 0.6 + 0.7 * rng.normal(0, 1, (N, D))
    role = np.where(rng.random(N) < 0.2, 'test', 'train').astype(object)
    return us, cs, role, ('knn', z)

def run(args):
    seed, wname = args
    rng = np.random.default_rng(seed); us, cs, role, G = (world_tree if wname == 'tree' else world_smooth)(rng)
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
    # entity features for the embedding graph: mean of that entity's training photos
    feat = np.zeros((N, D)); cnt = np.zeros(N)
    np.add.at(feat, TR[3], TR[0]); np.add.at(cnt, TR[3], 1); feat[cnt > 0] /= cnt[cnt > 0, None]
    perm = rng.permutation(N)
    def prior_fn(kind):
        def knn_prior(space, s, k, loo):
            m = known[:, k].copy()
            if loo: m[s] = False
            idx = np.where(m)[0]; d = ((space[idx] - space[s]) ** 2).sum(1); nb = idx[np.argsort(d)[:5]]
            c = np.bincount(us[nb, k], minlength=C) + 0.5; return c / c.sum()
        def tree_prior(gen, fam, s, k, loo):
            for grp in (gen, fam):
                m = (grp == grp[s]) & known[:, k]
                if loo: m[s] = False
                if m.sum(): break
            else: m = known[:, k].copy(); m[s] = False
            c = np.bincount(us[m, k], minlength=C) + 0.5; return c / c.sum()
        if kind == 'embed': return lambda s, k, loo=True: knn_prior(feat, s, k, loo)
        if G[0] == 'tree':
            gen, fam = G[1], G[2]
            if kind == 'shuf': gen, fam = gen[perm], fam[perm]
            return lambda s, k, loo=True: tree_prior(gen, fam, s, k, loo)
        z = G[1][perm] if kind == 'shuf' else G[1]
        return lambda s, k, loo=True: knn_prior(z, s, k, loo)
    def lam_k(pf):
        r = []
        for f in range(K):
            ks = [i for i in tr if known[i, f]]
            a = np.mean([pf(i, f).argmax() == us[i, f] for i in ks]); r.append(np.clip((a - 1 / C) / (1 - 1 / C), 0, 1))
        return 0.6 * np.array(r)
    PR = {kind: prior_fn(kind) for kind in ('true', 'embed', 'shuf')}
    E = {kind: np.array([pf(s, k) for s, k in zip(TR[3], TR[1])]) for kind, pf in PR.items()}
    E['noloo'] = np.array([PR['true'](s, k, False) for s, k in zip(TR[3], TR[1])])
    L = {kind: lam_k(PR[kind]) for kind in ('true', 'embed', 'shuf')}
    U = np.full((len(TR[2]), C), 1 / C)
    def train(lr, lam, Et):
        X, k, y, _ = TR; n = len(y); Y = np.eye(C)[y]; W = np.zeros((K, C, D)); b = np.zeros((K, C))
        l = np.zeros(n) if lam is None else (np.full(n, lam) if np.isscalar(lam) else lam[k])
        Q = (1 - l[:, None]) * Y + (l[:, None] * Et if Et is not None else 0)
        for ep in range(EP):
            for bi in np.array_split(rng.permutation(n), n // BS):
                z = np.einsum('ncd,nd->nc', W[k[bi]], X[bi]) + b[k[bi]]; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                g = Q[bi] - p; GW = np.zeros_like(W); GB = np.zeros_like(b)
                np.add.at(GW, k[bi], g[:, :, None] * X[bi][:, None, :]); np.add.at(GB, k[bi], g)
                W += lr * (GW / len(bi) - WD * W); b += lr * GB / len(bi)
        X, k, y, s = TE; z = np.einsum('ncd,nd->nc', W[k], X) + b[k]; return z.argmax(1) == y
    arms = {'1 SFT gold': [(None, None)], '2 label smoothing': [(0.1, U), (0.3, U)],
            '3 shrinkage FT, true graph': [(L['true'], E['true'])], '4 shrinkage FT, fixed l=0.3': [(0.3, E['true'])],
            '5 shrinkage FT, embed graph': [(L['embed'], E['embed'])], '6 shrinkage FT, shuffled graph': [(L['shuf'], E['shuf'])],
            '7 arm 3 without leave-one-out': [(L['true'], E['noloo'])]}
    out = {}
    for name, opts in arms.items():
        best = None
        for lam, Et in opts:
            for lr in LR:
                a = train(lr, lam, Et)
                if best is None or a.mean() > best[0]: best = (a.mean(), [a[TE[1] == f].mean() for f in range(K)])
        out[name] = best
    return out, L

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    n = int(sys.argv[1])
    for w in ('tree', 'smooth'):
        with Pool(8) as pl: R = pl.map(run, [(s, w) for s in range(n)])
        keys = list(R[0][0]); A = np.array([[r[0][k][0] for k in keys] for r in R]) * 100
        PF = np.array([[r[0][k][1] for k in keys] for r in R]) * 100
        lt = {kk: np.mean([r[1][kk] for r in R], 0).round(2) for kk in ('true', 'embed', 'shuf')}
        print(f"\n== world {w}, {n} paired seeds. lambda_k true {lt['true']} embed {lt['embed']} shuffled {lt['shuf']}")
        T = {10: 2.262, 20: 2.093}.get(n, 2.0); h = 0; 
        def ci(d): h = T * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}]"
        i3 = keys.index('3 shrinkage FT, true graph')
        print(f"{'arm':34s} {'test':>6s}  per attribute h=.9 .8 .6 .4 .25 .1    arm3 minus arm")
        for i, k in enumerate(keys):
            print(f"{k:34s} {A[:, i].mean():6.1f}  {' '.join(f'{v:4.0f}' for v in PF[:, i].mean(0))}    {ci(A[:, i3] - A[:, i]) if i != i3 else ''}")
