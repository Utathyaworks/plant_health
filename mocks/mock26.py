"""Mock 26 (numpy): placement-grounded fine-tuning (PGFT) vs fair SFT baselines with a SHARED hidden layer.
World: tree world of mock 24 (12 fam x 5 gen x 5 sp, 6 attributes h = .9 .8 .6 .4 .25 .1, 10 unseen genera).
Model: x (32) -> h = relu(W1 x) (64, shared) -> heads: attribute k (4-way), genus (seen genera), family.
'Placement input': attribute head also reads [p(genus|x), p(family|x)] (detached), like answering after naming the genus.
Recognition data: every training species, 3 photos with genus/family labels (used by arms that use taxonomy).
Arms (all: 60 epochs, batch 32, SGD, WD 1e-3, best lr on TEST for every arm alike):
  1 SFT gold (shared MLP)                    2 SFT + taxonomy multitask (genus/family heads, no placement input)
  3 hierarchical-CoT SFT (VL-Taxon-like): multitask + placement input, gold targets
  4 retrieval: 10 nearest training photos vote their known facts
  5 PGFT: arm 3 + relatives' leave-one-out soft targets (l_k = 0.6 clip rho_k) + counterfactual placement
       (per attribute item, a copy with placement set to a random other training genus g' (and its family), target = g' table)
  6 PGFT without counterfactual placement    7 PGFT with shuffled taxonomy
Added before any multi-seed run: 8 label smoothing, 9 DFT (grad x p_gold), 10 Proximal SFT (ratio to epoch-start policy, clipped at 1.2).
Added after the first 20-seed run (fairness: same facts as PGFT/retrieval): 11 SFT + claims, 12 hier-CoT + claims, 13 DFT + claims.
Criterion fixed before running: arm 5 beats the best of arms 1-3 and 8-10 by >= 3 points (paired 95% CI above 0) and beats arm 4;
arm 7 does not beat arm 1."""
import numpy as np, mock24 as M
K, C, D, HD = 6, 4, 32, 64; LR = (0.003, 0.01, 0.03, 0.1, 0.3); EP, BS, WD = 60, 32, 1e-3

def run(seed):
    rng = np.random.default_rng(seed); us, cs, role, G = M.world_tree(rng); gen0, fam0 = G[1], G[2]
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
    TR0 = items(tr, asked); TRC = items(tr, known); TR = TR0; TE = items(te, n=4); seen = np.isin(gen0[TE[3]], gen0[tr])
    RX = np.array([cs[i] + 0.6 * rng.normal(0, 1, D) for i in tr for _ in range(3)]); RE = np.repeat(tr, 3)
    perm = rng.permutation(N)
    def setup(gen, fam):
        gs = np.unique(gen[tr]); fs = np.unique(fam[tr]); gi = {g: j for j, g in enumerate(gs)}; fi = {f: j for j, f in enumerate(fs)}
        def tab(grp, s=None):
            T = np.zeros((len(np.unique(grp[tr])), K, C)); ids = np.unique(grp[tr])
            for j, g in enumerate(ids):
                m = np.isin(np.arange(N), tr) & (grp == g)
                if s is not None: m[s] = False
                for k in range(K): T[j, k] = np.bincount(us[m & known[:, k], k], minlength=C) + 0.5
            return T / T.sum(2, keepdims=True)
        TG = tab(gen)
        rho = []
        for k in range(K):
            a = []
            for g in gs:
                sp = [i for i in tr if gen[i] == g and known[i, k]]; a += [us[i, k] == us[j, k] for x_, i in enumerate(sp) for j in sp[x_ + 1:]]
            rho.append(np.clip((np.mean(a) - .25) / .75, 0, 1) if a else 0)
        lam = 0.6 * np.array(rho)
        E = np.array([M_prior(gen, fam, known, us, s, k) for s, k in zip(TR[3], TR[1])])
        gfam = np.array([fi[fam[tr][list(gen[tr]).index(g)]] for g in gs])
        return gs, fs, gi, fi, TG, lam, E, gfam
    def train(lr, gen, fam, use_tax, use_place, soft, cf, var='gold', claims=0):
        nonlocal TR
        TR = TRC if claims else TR0
        gs, fs, gi, fi, TG, lam, E, gfam = setup(gen, fam); NG, NF = len(gs), len(fs)
        r = lambda *s: rng.normal(0, 1, s)
        P = dict(W1=r(HD, D) * np.sqrt(2 / D), b1=np.zeros(HD), Wa=np.zeros((K, C, HD)), ba=np.zeros((K, C)),
                 Ua=np.zeros((K, C, NG)), Va=np.zeros((K, C, NF)), Wg=np.zeros((NG, HD)), bg=np.zeros(NG), Wf=np.zeros((NF, HD)), bf=np.zeros(NF))
        X, k, y, s = TR; n = len(y); Q = np.eye(C)[y]
        if soft: l = lam[k][:, None]; Q = (1 - l) * Q + l * E
        if var == 'ls': Q = 0.9 * Q + 0.1 / C
        yg = np.array([gi[gen[e]] for e in RE]); yf = np.array([fi[fam[e]] for e in RE])
        sm = lambda z: (lambda e: e / e.sum(1, keepdims=True))(np.exp(z - z.max(1, keepdims=True)))
        def fwd(Xb): a1 = Xb @ P['W1'].T + P['b1']; return a1, np.maximum(a1, 0)
        def place(h): return sm(h @ P['Wg'].T + P['bg']), sm(h @ P['Wf'].T + P['bf'])
        def attr_p(Xa, ka):
            _, hh = fwd(Xa); z = np.einsum('nch,nh->nc', P['Wa'][ka], hh) + P['ba'][ka]; return sm(z)
        for ep in range(EP):
            if var == 'psft': pold = attr_p(X, k)[np.arange(n), y]
            rb = np.array_split(rng.permutation(len(RX)), n // BS)
            for t, bi in enumerate(np.array_split(rng.permutation(n), n // BS)):
                G_ = {kk: np.zeros_like(v) for kk, v in P.items()}
                Xb, kb, Qb = X[bi], k[bi], Q[bi]; a1, h = fwd(Xb); pg, pf = place(h)
                if use_place:
                    PGi, PFi = pg, pf
                    if cf:  # counterfactual copies: placement swapped to a random other genus, target = that genus' table
                        gp = rng.integers(0, NG, len(bi)); own = np.array([gi.get(gen[e], -1) for e in s[bi]]); gp = np.where(gp == own, (gp + 1) % NG, gp)
                        Xb = np.concatenate([Xb, Xb]); kb = np.concatenate([kb, kb]); a1 = np.concatenate([a1, a1]); h = np.concatenate([h, h])
                        PGi = np.concatenate([PGi, np.eye(NG)[gp]]); PFi = np.concatenate([PFi, np.eye(NF)[gfam[gp]]])
                        Qb = np.concatenate([Qb, TG[gp, kb[:len(bi)]]])
                else: PGi, PFi = np.zeros((len(Xb), NG)), np.zeros((len(Xb), NF))
                z = np.einsum('nch,nh->nc', P['Wa'][kb], h) + P['ba'][kb] + np.einsum('ncg,ng->nc', P['Ua'][kb], PGi) + np.einsum('ncf,nf->nc', P['Va'][kb], PFi)
                pz = sm(z); g = Qb - pz; m = len(Xb)
                if var == 'dft': g = g * pz[np.arange(m), y[bi]][:, None]
                if var == 'psft': g = g * (pz[np.arange(m), y[bi]] / pold[bi] < 1.2)[:, None] * (pz[np.arange(m), y[bi]] / pold[bi])[:, None]
                np.add.at(G_['Wa'], kb, g[:, :, None] * h[:, None]); np.add.at(G_['ba'], kb, g)
                np.add.at(G_['Ua'], kb, g[:, :, None] * PGi[:, None]); np.add.at(G_['Va'], kb, g[:, :, None] * PFi[:, None])
                dh = np.einsum('nch,nc->nh', P['Wa'][kb], g); dW1 = (dh * (a1 > 0)).T @ Xb; db1 = (dh * (a1 > 0)).sum(0)
                for kk, v in (('Wa', G_['Wa']), ('ba', G_['ba']), ('Ua', G_['Ua']), ('Va', G_['Va'])): G_[kk] = v / m
                G_['W1'] += dW1 / m; G_['b1'] += db1 / m
                if use_tax:
                    ri = rb[t % len(rb)]; ra1, rh = fwd(RX[ri]); rpg, rpf = place(rh)
                    gg = np.eye(NG)[yg[ri]] - rpg; gf = np.eye(NF)[yf[ri]] - rpf; mm = len(ri)
                    G_['Wg'] += gg.T @ rh / mm; G_['bg'] += gg.mean(0); G_['Wf'] += gf.T @ rh / mm; G_['bf'] += gf.mean(0)
                    rdh = gg @ P['Wg'] + gf @ P['Wf']; G_['W1'] += (rdh * (ra1 > 0)).T @ RX[ri] / mm; G_['b1'] += (rdh * (ra1 > 0)).mean(0)
                for kk in P: P[kk] += lr * (np.clip(G_[kk], -5, 5) - WD * P[kk] * (kk[0] in 'WUV'))
        Xt, kt = TE[0], TE[1]; _, h = fwd(Xt); pg, pf = place(h)
        if not use_place: pg, pf = np.zeros_like(pg), np.zeros_like(pf)
        z = np.einsum('nch,nh->nc', P['Wa'][kt], h) + P['ba'][kt] + np.einsum('ncg,ng->nc', P['Ua'][kt], pg) + np.einsum('ncf,nf->nc', P['Va'][kt], pf)
        a = z.argmax(1) == TE[2]; return np.array([a.mean(), a[seen].mean(), a[~seen].mean()])
    out = {}
    specs = {'1 SFT gold (shared MLP)': (gen0, fam0, 0, 0, 0, 0), '2 SFT + taxonomy multitask': (gen0, fam0, 1, 0, 0, 0),
             '3 hierarchical-CoT SFT (VL-Taxon-like)': (gen0, fam0, 1, 1, 0, 0), '5 PGFT': (gen0, fam0, 1, 1, 1, 1),
             '6 PGFT without counterfactual': (gen0, fam0, 1, 1, 1, 0), '7 PGFT shuffled taxonomy': (gen0[perm], fam0[perm], 1, 1, 1, 1),
             '8 SFT + label smoothing 0.1': (gen0, fam0, 0, 0, 0, 0, 'ls'), '9 DFT (Wu et al. 2025)': (gen0, fam0, 0, 0, 0, 0, 'dft'),
             '10 Proximal SFT (eps 0.2)': (gen0, fam0, 0, 0, 0, 0, 'psft'),
             '11 SFT + claims (all known facts)': (gen0, fam0, 0, 0, 0, 0, 'gold', 1),
             '12 hier-CoT SFT + claims': (gen0, fam0, 1, 1, 0, 0, 'gold', 1),
             '13 DFT + claims': (gen0, fam0, 0, 0, 0, 0, 'dft', 1)}
    for name, sp in specs.items():
        out[name] = max((train(lr, *sp) for lr in LR), key=lambda v: v[0])
    d = ((TE[0][:, None] - RX[None]) ** 2).sum(2); nb = RE[np.argsort(d, 1)[:, :10]]; a = []
    for i in range(len(TE[0])):
        kk = TE[1][i]; v = [us[e, kk] for e in nb[i] if known[e, kk]]; a.append((np.bincount(v, minlength=C) + 1e-3 * rng.random(C)).argmax() == TE[2][i])
    a = np.array(a); out['4 retrieval (10-NN facts)'] = np.array([a.mean(), a[seen].mean(), a[~seen].mean()])
    return out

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
    keys = sorted(R[0]); A = np.array([[r[k] for k in keys] for r in R]) * 100
    T = {10: 2.262, 20: 2.093}.get(n, 2.0)
    def ci(d): h = T * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}]"
    i5 = keys.index('5 PGFT'); print(f"mock 26, {n} paired seeds")
    print(f"{'arm':40s} {'test':>6s} {'seen genus':>11s} {'unseen genus':>13s}   arm5 minus arm")
    for i, k in enumerate(keys):
        print(f"{k:40s} {A[:, i, 0].mean():6.1f} {A[:, i, 1].mean():11.1f} {A[:, i, 2].mean():13.1f}   {ci(A[:, i5, 0] - A[:, i, 0]) if i != i5 else ''}")
