"""Mock test v4 (numpy, synthetic; mechanism check, not VLM evidence).
World: 40 genera x 5 species, 12 binary attributes, attribute ~ Bernoulli(theta_genus) with coherence coh. Photos =
genus prototype + species offset + noise. KB records each training fact with prob kb_cov. 34 genera seen in training
(4 training species each, 1 held out); 6 genera entirely unseen (all 5 species held out).
Model = recogniser q(genus | photo) = softmax(V [x,1])  +  head p(yes | photo, a) = sum_g q(g|photo) sigmoid(w[g,a]).
Recogniser without taxonomic supervision: weakly trained (1 photo of a quarter of the training species).
Taxonomic supervision (TAX): recogniser trained on 4 photos of every training species with genus labels
   (in the VLM: 'which genus / family is the plant in the photo?' questions on training photos).
Knowledge reconstruction:
   RECON   a question for every recorded KB fact of a training species (gold)
   IMPUTE  a question for every unrecorded fact, target = relatives' leave-one-out evidence (soft)
   GENUS   text questions naming the genus ('plants of genus g: is attribute a typical?'), target = genus aggregate
EAPO = TAX + RECON + IMPUTE + GENUS + kin targets, then RL with the evidence-smoothed reward and KL to the SFT model.
Control: shuffled taxonomy (genus labels permuted across species everywhere)."""
import numpy as np
G, S, A, DIM, GS = 40, 5, 12, 24, 34
def run(seed, coh=0.9, kb_cov=0.4, q_per=2, lam=0.3, shuffle=False, rl_steps=150, beta=0.04, sp_off=0.7, noise=1.0,
        tax_sup=False, recon=False, impute=False, genus_q=False, kin=False, do_rl=False):
    rng = np.random.default_rng(seed)
    th = np.where(rng.random((G, A)) < 0.5, coh, 1 - coh); gen = np.repeat(np.arange(G), S); N = G * S
    attr = (rng.random((N, A)) < th[gen]).astype(float); kb = rng.random((N, A)) < kb_cov
    proto = rng.normal(0, 1, (G, DIM)); off = rng.normal(0, sp_off, (N, DIM))
    photo = lambda s, k: proto[gen[s]] + off[s] + rng.normal(0, noise, (k, DIM))
    train = [s for s in range(N) if gen[s] < GS and s % S]; test_seen = [s for s in range(N) if gen[s] < GS and s % S == 0]
    test_unseen = [s for s in range(N) if gen[s] >= GS]
    tax = gen.copy()
    if shuffle: tax[train] = rng.permutation(tax[train])        # relatives / genus labels of training species are random
    # recogniser
    rs = train if tax_sup else list(rng.choice(train, len(train) // 4, replace=False))
    k_img = 4 if tax_sup else 1
    Xr = np.vstack([photo(s, k_img) for s in rs]); Yr = np.repeat([tax[s] for s in rs], k_img)
    Xr1 = np.hstack([Xr, np.ones((len(Xr), 1))]); V = np.zeros((DIM + 1, G))
    for _ in range(1500):
        Z = Xr1 @ V; Z -= Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
        P[np.arange(len(Yr)), Yr] -= 1; V -= 0.05 * Xr1.T @ P / len(Yr) + 1e-3 * V
    def q_of(x):
        z = np.append(x, 1) @ V; z -= z.max(); p = np.exp(z); return p / p.sum()
    rec_tr = [(s, a) for s in train for a in range(A) if kb[s, a]]; glob = np.mean([attr[s, a] for s, a in rec_tr])
    def ev(s, a):
        rel = [t for t in train if tax[t] == tax[s] and t != s and kb[t, a]]
        return (attr[rel, a].sum() + glob) / (len(rel) + 1)
    R = []   # (q, a, gold or nan, e, has_gold)
    for s in train:
        asked = set(a for a in rng.choice(A, q_per, replace=False) if kb[s, a])
        for a in range(A):
            x = photo(s, 1)[0]
            if a in asked or (recon and kb[s, a]): R.append((q_of(x), a, attr[s, a], ev(s, a), 1.0))
            elif impute and not kb[s, a]: R.append((q_of(x), a, np.nan, ev(s, a), 0.0))
    if genus_q:
        for g in range(GS):
            mem = [t for t in train if tax[t] == g]
            for a in range(A):
                rec = [t for t in mem if kb[t, a]]
                if rec:
                    oh = np.zeros(G); oh[g] = 1; R.append((oh, a, np.nan, (attr[rec, a].sum() + glob) / (len(rec) + 1), 0.0))
    Q = np.array([r[0] for r in R]); Ai = np.array([r[1] for r in R]); Y = np.array([r[2] for r in R])
    E = np.array([r[3] for r in R]); H = np.array([r[4] for r in R])
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    def prob(w, Q, Ai): return np.clip((Q * sig(w[:, Ai]).T).sum(1), 1e-6, 1 - 1e-6)
    def grad(w, Q, Ai, coef):
        s_ = sig(w[:, Ai]).T; dp = Q * s_ * (1 - s_); gw = np.zeros_like(w)
        for a in range(A):
            m = Ai == a; gw[:, a] += (coef[m, None] * dp[m]).sum(0)
        return gw
    lg = lam if kin else 0.0
    T = np.where(H > 0, (1 - lg) * np.nan_to_num(Y) + lg * E, E); w = np.zeros((G, A))
    for _ in range(600):
        p = prob(w, Q, Ai); w += 20 * grad(w, Q, Ai, T / p - (1 - T) / (1 - p)) / len(T)
    if do_rl:
        w0 = w.copy()
        for step in range(rl_steps):
            r_ = lam * min(1, step / (0.5 * rl_steps)); idx = rng.choice(len(E), 64, replace=False)
            p = prob(w, Q[idx], Ai[idx]); smp = rng.random((8, len(idx))) < p
            evr = np.where(smp, E[idx], 1 - E[idx]); cor = smp == (np.nan_to_num(Y[idx]) > 0.5)
            Rw = np.where(H[idx] > 0, (1 - r_) * cor + r_ * evr, evr); adv = Rw - Rw.mean(0); gw = np.zeros_like(w)
            for k in range(8): gw += grad(w, Q[idx], Ai[idx], adv[k] * np.where(smp[k], 1 / p, -1 / (1 - p))) / 8
            gw -= beta * (w - w0) * len(idx); w += 5 * gw / len(idx)
    def evaluate(sp):
        Qt, At, Yt, hit = [], [], [], []
        for s in sp:
            for x in photo(s, 3):
                q = q_of(x); hit.append(q.argmax() == gen[s])
                for a in range(A): Qt.append(q); At.append(a); Yt.append(attr[s, a])
        p = prob(w, np.array(Qt), np.array(At)); y = np.array(Yt)
        return 100 * ((p > 0.5) == (y > 0.5)).mean(), 100 * np.mean(hit)
    a_s, r_s = evaluate(test_seen); a_u, _ = evaluate(test_unseen)
    return a_s, a_u, r_s
CONFIGS = [("SFT (benchmark questions)", dict()),
           ("+ taxonomic supervision", dict(tax_sup=True)),
           ("+ reconstruction", dict(recon=True)),
           ("+ reconstruction + imputation", dict(recon=True, impute=True)),
           ("+ tax + recon + impute", dict(tax_sup=True, recon=True, impute=True)),
           ("+ tax + recon + impute + genus questions", dict(tax_sup=True, recon=True, impute=True, genus_q=True)),
           ("EAPO: all + kin targets + RL", dict(tax_sup=True, recon=True, impute=True, genus_q=True, kin=True, do_rl=True))]
if __name__ == "__main__":
    for world, tag in [(dict(), "KB 40% complete, genus coherence 0.9"), (dict(shuffle=True), "CONTROL: shuffled taxonomy"),
                       (dict(coh=0.6), "weak genus coherence 0.6")]:
        print(f"\n{tag}   (8 seeds; mean ± sd)")
        print(f"  {'method':42s} {'seen-genus acc':>15s} {'unseen-genus acc':>17s} {'genus recog.':>13s}")
        for name, cfg in CONFIGS:
            r = np.array([run(s, **world, **cfg) for s in range(8)])
            print(f"  {name:42s} {r[:,0].mean():9.1f}±{r[:,0].std():3.1f} {r[:,1].mean():11.1f}±{r[:,1].std():3.1f} {r[:,2].mean():9.1f}")
