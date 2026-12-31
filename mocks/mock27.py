"""Mock 27 (numpy): transfer-tree adapters. Worlds of mock 24 (tree: 12 fam x 5 gen x 5 sp, 10 unseen genera; smooth: 300 entities
on a latent z, no hierarchy, 20% test). 6 attributes, 4 values, h = .9 .8 .6 .4 .25 .1. Training items: (entity, attribute) asked w.p. 0.5, 3 photos.
Model: logits = W0[k] x + b0[k] + c1[n1(e)][k] + c2[n2(e)][k] + cl[e][k]   (root + coarse node + fine node + leaf adapters, bias adapters)
weight decay grows with depth (coarse 1e-4, fine 1e-3, leaf 1e-2; W0/b0 1e-3), so shared knowledge sits high in the tree.
Test (unseen entity): leaf dropped; nodes from a router: p(n|x) softmax trained on recognition photos (3 per training entity) with node labels.
  logits = W0 x + b0 + sum_n p1(n|x) c1[n] + sum_n p2(n|x) c2[n]
Trees (12 coarse, 60 fine; training entities only):
  true   : tree world = family/genus; smooth world = k-means on the latent z (oracle)
  embed  : k-means on mean training-photo features (fine), k-means of fine centres (coarse)
  grad   : transfer tree. Warm-up SFT 10 epochs; per entity, gradient of its loss w.r.t. (W0, b0) on its asked items, L2-normalised;
           k-means on gradients (fine 60), k-means of fine centres (coarse 12)
  random : random fine/coarse labels
Arms: 1 SFT (W0, b0) | 2 tree true | 3 tree embed | 4 tree grad | 5 tree random. SGD, 60 epochs, batch 32, best lr on TEST for all alike.
Criterion fixed before running: arm 4 beats arms 1 and 3 by >= 3 points (paired 95% CI above 0) in both worlds; arm 5 does not beat arm 1."""
import numpy as np, mock24 as M
K, C, D = 6, 4, 32; LR = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0); EP, BS = 60, 32

def kmeans(X, k, rng, it=30):
    c = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(it):
        a = ((X[:, None] - c[None]) ** 2).sum(2).argmin(1)
        c = np.array([X[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
    return a, c

def sm(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def run(args):
    seed, wname = args
    rng = np.random.default_rng(seed); us, cs, role, G = (M.world_tree if wname == 'tree' else M.world_smooth)(rng)
    N = len(us); tr = np.where(role == 'train')[0]; te = np.where(role == 'test')[0]
    asked = np.zeros(us.shape, bool); asked[tr] = rng.random((len(tr), K)) < 0.5
    def items(sp, mask=None, n=3):
        X, k, y, s = [], [], [], []
        for i in sp:
            for f in range(K):
                if mask is not None and not mask[i, f]: continue
                for _ in range(n): X.append(cs[i] + 0.6 * rng.normal(0, 1, D)); k.append(f); y.append(us[i, f]); s.append(i)
        return np.array(X), np.array(k), np.array(y), np.array(s)
    TR = items(tr, asked); TE = items(te, n=4); X, k, y, s = TR; n = len(y); Y = np.eye(C)[y]
    RX = np.array([cs[i] + 0.6 * rng.normal(0, 1, D) for i in tr for _ in range(3)]); RE = np.repeat(tr, 3)
    def sgd_sft(lr, ep, W=None, b=None):
        W = np.zeros((K, C, D)) if W is None else W; b = np.zeros((K, C)) if b is None else b
        for _ in range(ep):
            for bi in np.array_split(rng.permutation(n), n // BS):
                g = Y[bi] - sm(np.einsum('ncd,nd->nc', W[k[bi]], X[bi]) + b[k[bi]])
                GW = np.zeros_like(W); GB = np.zeros_like(b); np.add.at(GW, k[bi], g[:, :, None] * X[bi][:, None]); np.add.at(GB, k[bi], g)
                W += lr * (GW / len(bi) - 1e-3 * W); b += lr * GB / len(bi)
        return W, b
    # ---- trees (labels for training entities)
    trees = {}
    if G[0] == 'tree': trees['true'] = (G[2][tr], G[1][tr])
    else:
        a2, c2 = kmeans(G[1][tr], 60, rng); a1c, _ = kmeans(c2, 12, rng); trees['true'] = (a1c[a2], a2)
    feat = np.array([X[s == e].mean(0) if (s == e).any() else cs[e] for e in tr])
    a2, c2 = kmeans(feat, 60, rng); a1c, _ = kmeans(c2, 12, rng); trees['embed'] = (a1c[a2], a2)
    W, b = sgd_sft(0.1, 10); p = sm(np.einsum('ncd,nd->nc', W[k], X) + b[k]); g = Y - p
    GR = np.zeros((len(tr), K, C, D + 1)); pos = {e: j for j, e in enumerate(tr)}
    for i in range(n): GR[pos[s[i]], k[i]] += g[i][:, None] * np.append(X[i], 1)[None]
    GR = GR.reshape(len(tr), -1); GR /= np.linalg.norm(GR, axis=1, keepdims=True) + 1e-9
    a2, c2 = kmeans(GR, 60, rng); a1c, _ = kmeans(c2, 12, rng); trees['grad'] = (a1c[a2], a2)
    trees['random'] = (rng.integers(0, 12, len(tr)), rng.integers(0, 60, len(tr)))
    def router(lab, nc, lr):
        y_ = lab[[pos[e] for e in RE]]; Wr = np.zeros((nc, D)); br = np.zeros(nc)
        for _ in range(EP):
            for bi in np.array_split(rng.permutation(len(RX)), len(RX) // BS):
                gg = np.eye(nc)[y_[bi]] - sm(RX[bi] @ Wr.T + br); Wr += lr * (gg.T @ RX[bi] / len(bi) - 1e-3 * Wr); br += lr * gg.mean(0)
        return lambda Xt: sm(Xt @ Wr.T + br)
    def tree_model(tree, lr):
        l1, l2 = tree; n1 = l1[[pos[e] for e in s]]; n2 = l2[[pos[e] for e in s]]; le = np.array([pos[e] for e in s])
        W = np.zeros((K, C, D)); b = np.zeros((K, C)); c1 = np.zeros((12, K, C)); c2 = np.zeros((60, K, C)); cl = np.zeros((len(tr), K, C))
        for _ in range(EP):
            for bi in np.array_split(rng.permutation(n), n // BS):
                kb = k[bi]
                z = np.einsum('ncd,nd->nc', W[kb], X[bi]) + b[kb] + c1[n1[bi], kb] + c2[n2[bi], kb] + cl[le[bi], kb]
                g = Y[bi] - sm(z); m = len(bi)
                GW = np.zeros_like(W); np.add.at(GW, kb, g[:, :, None] * X[bi][:, None]); GB = np.zeros_like(b); np.add.at(GB, kb, g)
                G1 = np.zeros_like(c1); np.add.at(G1, (n1[bi], kb), g); G2 = np.zeros_like(c2); np.add.at(G2, (n2[bi], kb), g)
                GL = np.zeros_like(cl); np.add.at(GL, (le[bi], kb), g)
                W += lr * (GW / m - 1e-3 * W); b += lr * GB / m
                c1 += lr * (G1 / m - 1e-4 * c1); c2 += lr * (G2 / m - 1e-3 * c2); cl += lr * (GL / m - 1e-2 * cl)
        r1, r2 = router(l1, 12, lr), router(l2, 60, lr)
        Xt, kt = TE[0], TE[1]; P1, P2 = r1(Xt), r2(Xt)
        z = np.einsum('ncd,nd->nc', W[kt], Xt) + b[kt] + np.einsum('nj,njc->nc', P1, c1[:, kt].transpose(1, 0, 2)) + np.einsum('nj,njc->nc', P2, c2[:, kt].transpose(1, 0, 2))
        return (z.argmax(1) == TE[2]).mean()
    out = {}
    def sft_acc(lr):
        W, b = sgd_sft(lr, EP); return (np.einsum('ncd,nd->nc', W[TE[1]], TE[0]) + b[TE[1]]).argmax(1).__eq__(TE[2]).mean()
    out['1 SFT'] = max(sft_acc(lr) for lr in LR)
    for j, t in enumerate(('true', 'embed', 'grad', 'random')):
        out[f'{j + 2} tree {t}'] = max(tree_model(trees[t], lr) for lr in LR)
    # agreement of learned trees with the true fine level (adjusted for chance: purity)
    def purity(lab): return np.mean([np.bincount(trees['true'][1][lab == c]).max() / (lab == c).sum() for c in np.unique(lab)])
    return out, {t: purity(trees[t][1]) for t in trees}

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    n = int(sys.argv[1]); T = {10: 2.262, 20: 2.093}.get(n, 2.0)
    for w in ('tree', 'smooth'):
        with Pool(8) as pl: R = pl.map(run, [(s_, w) for s_ in range(n)])
        keys = list(R[0][0]); A = np.array([[r[0][kk] for kk in keys] for r in R]) * 100
        pu = {t: np.mean([r[1][t] for r in R]) for t in R[0][1]}
        def ci(d): h = T * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}]"
        i4 = keys.index('4 tree grad')
        print(f"\n== world {w}, {n} paired seeds. fine-node purity vs true tree: " + ' '.join(f'{t} {v:.2f}' for t, v in pu.items()))
        for i, kk in enumerate(keys): print(f"{kk:18s} {A[:, i].mean():6.1f}   {ci(A[:, i4] - A[:, i]) if i != i4 else ''}")
