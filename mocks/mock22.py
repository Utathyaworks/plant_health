"""Mock 22 (numpy, synthetic): does a field-aware relatives' reward make RL beat SFT on unseen species?
World: 12 families x 5 genera x 5 species. 6 property fields, 4 values each, inheritability h = .9 .8 .6 .4 .25 .1
(field value: family value -> genus keeps it w.p. h, else random -> species keeps the genus value w.p. h, else random).
Photos: x = family centre + genus offset + species offset + photo noise (D = 32), so the genus is only partly recognisable.
Split: per seen genus 4 training species + 1 test species; 2 whole genera per... (10 genera) unseen, test only.
Training questions: (training species, field) asked w.p. 0.5, 3 photos each. Knowledge base: asked facts + 30% more facts of
training species (never asked); used only for relatives' evidence e (genus relatives, leave-one-out; back-off family, global).
Field inheritability measured from training data only: rho_k = (within-genus agreement - chance) / (1 - chance) over pairs of
training species with known values; lambda_k = 0.6 * clip(rho_k, 0, 1). Fixed lambda arms use 0.3 (the EAPO setting).
Model: per-field linear softmax on the photo. Same updates for every arm (60 epochs, batch 32, SGD, weight decay 1e-3).
Learning rate: every arm gets the best of {0.0003 ... 1.0, 8 values} on TEST (optimistic for all arms alike).
  1 SFT, gold        2 SFT, soft target (1-l) gold + l e, l = 0.3     2F SFT, soft target, field-aware l_k
  3 GRPO, reward = correct (8 samples, R - mean)      4 GRPO, reward (1-l) correct + l e[a], l = 0.3 (EAPO)
  5 GRPO, field-aware reward, l_k                     6 arm 5 with shuffled taxonomy (evidence and l_k from random groups)
Criterion fixed before running (revised before any result, to the user's target of fixing SFT's wrong answers): 9 (SFT -> field-aware RL)
raises accuracy over 1, 2F, 7 and 8 and fixes more SFT-wrong answers than 7 and 8; and 5 beats 2F and 4 on seen-genus test species, paired 95% intervals above 0."""
import numpy as np
F_, G_, S_, K, C, D = 12, 5, 5, 6, 4, 32
H = np.array([.9, .8, .6, .4, .25, .1]); LR = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0); EP, BS, WD = 60, 32, 1e-3
def world(rng):
    fam = np.repeat(np.arange(F_), G_); gen = np.repeat(np.arange(F_ * G_), S_); sfam = fam[gen]
    uf = rng.integers(0, C, (F_, K))
    ug = np.where(rng.random((F_ * G_, K)) < H, uf[fam], rng.integers(0, C, (F_ * G_, K)))
    us = np.where(rng.random((len(gen), K)) < H, ug[gen], rng.integers(0, C, (len(gen), K)))
    cf = rng.normal(0, 1, (F_, D)); cg = cf[fam] + 0.8 * rng.normal(0, 1, (F_ * G_, D)); cs = cg[gen] + 0.7 * rng.normal(0, 1, (len(gen), D))
    unseen_g = rng.choice(F_ * G_, 10, replace=False)
    role = np.full(len(gen), 'train', object)
    for g in range(F_ * G_):
        sp = np.where(gen == g)[0]
        if g in unseen_g: role[sp] = 'unseen'
        else: role[rng.choice(sp)] = 'test'
    return gen, sfam, us, cs, role
def evidence(groups, fams, known, us, s, k, excl=True):
    for grp in (groups, fams):
        m = (grp == grp[s]) & known[:, k]
        if excl: m[s] = False
        if m.sum(): break
    else: m = known[:, k].copy(); m[s] = False
    c = np.bincount(us[m, k], minlength=C) + 0.5; return c / c.sum()
def run(seed):
    rng = np.random.default_rng(seed); gen, sfam, us, cs, role = world(rng); tr = np.where(role == 'train')[0]
    asked = np.zeros(us.shape, bool); asked[tr] = rng.random((len(tr), K)) < 0.5
    known = asked.copy(); known[tr] |= rng.random((len(tr), K)) < 0.3
    def items(sp, mask=None, n=3):
        X, k, y, s = [], [], [], []
        for i in sp:
            for f in range(K):
                if mask is not None and not mask[i, f]: continue
                for _ in range(n): X.append(cs[i] + 0.6 * rng.normal(0, 1, D)); k.append(f); y.append(us[i, f]); s.append(i)
        return np.array(X), np.array(k), np.array(y), np.array(s)
    TR = items(tr, asked); TE = items(np.where(role == 'test')[0], n=4); UN = items(np.where(role == 'unseen')[0], n=4)
    shuf_g = rng.permutation(gen); shuf_f = rng.permutation(sfam)
    def lam_k(groups):
        r = []
        for f in range(K):
            a = []
            for g in np.unique(groups):
                sp = [i for i in tr if groups[i] == g and known[i, f]]
                a += [us[i, f] == us[j, f] for x_, i in enumerate(sp) for j in sp[x_ + 1:]]
            ag = np.mean(a) if a else 0.25; r.append(np.clip((ag - 0.25) / 0.75, 0, 1))
        return 0.6 * np.array(r)
    def ev(groups, fams): return np.array([evidence(groups, fams, known, us, s, k) for s, k in zip(TR[3], TR[1])])
    E_true, E_shuf = ev(gen, sfam), ev(shuf_g, shuf_f); L_true, L_shuf = lam_k(gen), lam_k(shuf_g)
    def train(mode, lr, lam=None, E=None, init=None, ep_n=EP):
        X, k, y, _ = TR; n = len(y); Y = np.eye(C)[y]
        W, b = (init[0].copy(), init[1].copy()) if init is not None else (np.zeros((K, C, D)), np.zeros((K, C)))
        l = np.zeros(n) if lam is None else (np.full(n, lam) if np.isscalar(lam) else lam[k])
        for ep in range(ep_n):
            for bi in np.array_split(rng.permutation(n), n // BS):
                z = np.einsum('ncd,nd->nc', W[k[bi]], X[bi]) + b[k[bi]]; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                if mode == 'sft':
                    q = (1 - l[bi, None]) * Y[bi] + (l[bi, None] * E[bi] if E is not None else 0); g = q - p
                else:
                    a = np.array([rng.choice(C, 8, p=pp) for pp in p]); r = (a == y[bi, None]).astype(float)
                    if E is not None: r = (1 - l[bi, None]) * r + l[bi, None] * np.take_along_axis(E[bi], a, 1)
                    adv = r - r.mean(1, keepdims=True); g = np.zeros_like(p)
                    for j in range(8): g += adv[:, j:j + 1] * (np.eye(C)[a[:, j]] - p)
                    g /= 8
                gw = g[:, :, None] * X[bi][:, None, :]; GW = np.zeros_like(W); GB = np.zeros_like(b)
                np.add.at(GW, k[bi], gw); np.add.at(GB, k[bi], g)
                W += lr * (GW / len(bi) - WD * W); b += lr * GB / len(bi)
        return W, b
    def acc(Wb, S):
        W, b = Wb; X, k, y, _ = S; z = np.einsum('ncd,nd->nc', W[k], X) + b[k]; return (z.argmax(1) == y), k
    arms = {'1 SFT gold': ('sft', None, None), '2 SFT soft, l=0.3': ('sft', 0.3, E_true), '2F SFT soft, field-aware': ('sft', L_true, E_true),
            '3 GRPO, correct': ('rl', None, None), '4 GRPO, relatives reward l=0.3 (EAPO)': ('rl', 0.3, E_true),
            '5 GRPO, field-aware relatives reward': ('rl', L_true, E_true), '6 arm 5, shuffled taxonomy': ('rl', L_shuf, E_shuf)}
    arms.update({'7 SFT gold -> GRPO, correct': ('rl', None, None, 'sft'), '8 SFT gold -> GRPO, EAPO l=0.3': ('rl', 0.3, E_true, 'sft'),
                 '9 SFT gold -> GRPO, field-aware reward': ('rl', L_true, E_true, 'sft'), '10 SFT gold -> GRPO, field-aware, shuffled': ('rl', L_shuf, E_shuf, 'sft')})
    out = {}; sft = None
    for name, spec in arms.items():
        m, lam, E = spec[:3]; init = sft[0] if len(spec) > 3 else None; best = None
        for lr in LR:
            Wb = train(m, lr, lam, E, init, EP // 2 if init is not None else EP); a, k = acc(Wb, TE); u, _ = acc(Wb, UN)
            if best is None or a.mean() > best[0][0]: best = ((a.mean(), u.mean(), [a[k == f].mean() for f in range(K)], lr), Wb, a)
        if name == '1 SFT gold': sft = (best[1], best[2])
        w = ~sft[1]; out[name] = best[0] + (best[2][w].mean(), best[2][~w].mean())
    return out, L_true, L_shuf
if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    n = int(sys.argv[1])
    with Pool(8) as pl: R = pl.map(run, range(n))
    keys = list(R[0][0]); A = np.array([[r[0][k][0] for k in keys] for r in R]) * 100; U = np.array([[r[0][k][1] for k in keys] for r in R]) * 100
    PF = np.array([[r[0][k][2] for k in keys] for r in R]) * 100
    print(f"mock 22, {n} paired seeds. lambda_k measured (true taxonomy) {np.mean([r[1] for r in R], 0).round(2)}  shuffled {np.mean([r[2] for r in R], 0).round(2)}")
    m5 = keys.index('9 SFT gold -> GRPO, field-aware reward')
    def ci(d): h = 2.262 * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}] {int((d > 0).sum())}/{len(d)}"
    FX = np.array([[r[0][k][4] for k in keys] for r in R]) * 100; KP = np.array([[r[0][k][5] for k in keys] for r in R]) * 100
    print(f"{'arm':44s} {'seen-genus test':>15s} {'unseen genus':>12s} {'SFT-wrong fixed':>15s} {'SFT-right kept':>14s}  per field h=.9 .8 .6 .4 .25 .1   5 minus arm  lr")
    for i, k in enumerate(keys):
        lrs = [r[0][k][3] for r in R]
        print(f"{k:44s} {A[:, i].mean():8.1f} ({A[:, i].std():3.1f}) {U[:, i].mean():8.1f} {FX[:, i].mean():13.1f} {KP[:, i].mean():14.1f}     {' '.join(f'{v:4.0f}' for v in PF[:, i].mean(0))}    {ci(A[:, m5] - A[:, i]) if i != m5 else '':28s} {max(set(lrs), key=lrs.count)}")
