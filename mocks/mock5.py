"""Mock v5 (numpy, synthetic; mechanism check). Reward-based post-training only (RL), two-step policy:
   sample genus g ~ q(g | photo) = softmax(V [x,1]), then answer y ~ Bernoulli(sigmoid(w[g, a])).
Both V (recognition) and w (knowledge) are trained by group-relative policy gradient (8 samples / question, group-mean
baseline, Dr.GRPO style), with a pull toward the start parameters (KL proxy).
  GRPO (baseline)   benchmark questions only, reward = answer correct
  KR-RL (ours)      task pool = benchmark + reconstruction (recorded, unasked facts) + imputation (unrecorded facts);
                    reward = answer correct (gold) or relatives' evidence of the sampled answer (imputed)
                    + taxonomy process reward c_tax * [sampled genus = true genus]  (photo questions of training plants)
  ablations: KR-RL without taxonomy reward; KR-RL without imputation; taxonomy reward only.
Start model: weak recogniser (trained on a quarter of training species, 1 photo each), knowledge head at zero.
World as mock4: 40 genera x 5 species, 12 attributes, KB 40% complete; 34 seen genera (1 species held out), 6 unseen."""
import numpy as np
G, S, A, DIM, GS = 40, 5, 12, 24, 34
def run(seed, coh=0.9, kb_cov=0.4, q_per=2, shuffle=False, steps=800, c_tax=0.5, recon=False, impute=False, tax_r=False,
        beta=0.02, lr_w=3.0, lr_v=0.3):
    rng = np.random.default_rng(seed)
    th = np.where(rng.random((G, A)) < 0.5, coh, 1 - coh); gen = np.repeat(np.arange(G), S); N = G * S
    attr = (rng.random((N, A)) < th[gen]).astype(float); kb = rng.random((N, A)) < kb_cov
    proto = rng.normal(0, 1, (G, DIM)); off = rng.normal(0, 0.7, (N, DIM))
    photo = lambda s, k: proto[gen[s]] + off[s] + rng.normal(0, 1.0, (k, DIM))
    train = [s for s in range(N) if gen[s] < GS and s % S]; t_seen = [s for s in range(N) if gen[s] < GS and s % S == 0]
    t_unseen = [s for s in range(N) if gen[s] >= GS]
    tax = gen.copy()
    if shuffle: tax[train] = rng.permutation(tax[train])
    # start model: weak recogniser
    rs = list(rng.choice(train, len(train) // 4, replace=False))
    Xr = np.hstack([np.vstack([photo(s, 1) for s in rs]), np.ones((len(rs), 1))]); Yr = np.array([tax[s] for s in rs])
    V = np.zeros((DIM + 1, G))
    for _ in range(1500):
        Z = Xr @ V; Z -= Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
        P[np.arange(len(Yr)), Yr] -= 1; V -= 0.05 * Xr.T @ P / len(Yr) + 1e-3 * V
    def qs(X1):
        Z = X1 @ V; Z -= Z.max(1, keepdims=True); P = np.exp(Z); return P / P.sum(1, keepdims=True)
    rec_tr = [(s, a) for s in train for a in range(A) if kb[s, a]]; glob = np.mean([attr[s, a] for s, a in rec_tr])
    def ev(s, a):
        rel = [t for t in train if tax[t] == tax[s] and t != s and kb[t, a]]
        return (attr[rel, a].sum() + glob) / (len(rel) + 1)
    R = []   # (species, attribute, gold or nan, evidence)
    for s in train:
        asked = set(a for a in rng.choice(A, q_per, replace=False) if kb[s, a])
        for a in range(A):
            if a in asked or (recon and kb[s, a]): R.append((s, a, attr[s, a], ev(s, a)))
            elif impute and not kb[s, a]: R.append((s, a, np.nan, ev(s, a)))
    Sp = np.array([r[0] for r in R]); Ai = np.array([r[1] for r in R]); Y = np.array([r[2] for r in R]); E = np.array([r[3] for r in R])
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    w = np.zeros((G, A)); V0 = V.copy(); w0 = w.copy(); K = 8
    for step in range(steps):
        ramp = min(1.0, step / (0.3 * steps))
        idx = rng.choice(len(R), 32, replace=False)
        X1 = np.hstack([np.vstack([photo(Sp[i], 1) for i in idx]), np.ones((len(idx), 1))])
        q = qs(X1)
        gV = np.zeros_like(V); gw = np.zeros_like(w); rew = np.zeros((K, len(idx))); gs = np.zeros((K, len(idx)), int); ys = np.zeros((K, len(idx)))
        for k in range(K):
            g = np.array([rng.choice(G, p=qi) for qi in q]); p = sig(w[g, Ai[idx]]); y = (rng.random(len(idx)) < p).astype(float)
            has = ~np.isnan(Y[idx])
            r = np.where(has, (y == np.nan_to_num(Y[idx])).astype(float), np.where(y > 0, E[idx], 1 - E[idx]))
            if tax_r: r = r + ramp * c_tax * (g == tax[Sp[idx]])
            rew[k] = r; gs[k] = g; ys[k] = y
        adv = rew - rew.mean(0)
        for k in range(K):
            g = gs[k]; p = sig(w[g, Ai[idx]]); oh = np.zeros_like(q); oh[np.arange(len(idx)), g] = 1
            gV += X1.T @ (adv[k][:, None] * (oh - q)) / K
            np.add.at(gw, (g, Ai[idx]), adv[k] * (ys[k] - p) / K)
        V += lr_v * (gV / len(idx) - beta * (V - V0)); w += lr_w * (gw / len(idx) - beta * (w - w0))
    def evaluate(sp):
        X1 = np.hstack([np.vstack([photo(s, 3) for s in sp]), np.ones((3 * len(sp), 1))]); q = qs(X1)
        ss = np.repeat(sp, 3); hit = 100 * np.mean(q.argmax(1) == gen[ss])
        p = q @ sig(w)                                              # marginal over the genus step, all attributes
        return 100 * np.mean((p > 0.5) == (attr[ss] > 0.5)), hit
    a_s, h = evaluate(t_seen); a_u, _ = evaluate(t_unseen)
    return a_s, a_u, h
CONFIGS = [("GRPO: benchmark questions, answer reward", dict()),
           ("taxonomy reward only (benchmark questions)", dict(tax_r=True)),
           ("KR-RL without taxonomy reward", dict(recon=True, impute=True)),
           ("KR-RL without imputation", dict(recon=True, tax_r=True)),
           ("KR-RL (recon + impute + taxonomy reward)", dict(recon=True, impute=True, tax_r=True))]
if __name__ == "__main__":
    import sys
    worlds = [(dict(), "KB 40% complete, genus coherence 0.9"), (dict(shuffle=True), "CONTROL: shuffled taxonomy")]
    for world, tag in worlds:
        print(f"\n{tag}   (6 seeds; RL only, same steps for every method)", flush=True)
        print(f"  {'method':44s} {'seen-genus acc':>15s} {'unseen-genus':>13s} {'genus recog.':>13s}")
        for name, cfg in CONFIGS:
            r = np.array([run(s, **world, **cfg) for s in range(6)])
            print(f"  {name:44s} {r[:,0].mean():9.1f}±{r[:,0].std():3.1f} {r[:,1].mean():9.1f}±{r[:,1].std():3.1f} {r[:,2].mean():9.1f}", flush=True)
