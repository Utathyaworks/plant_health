"""Mock test v3 (numpy, synthetic). The knowledge base is INCOMPLETE (each species' attribute recorded with prob kb_cov),
as in the real KB. Methods (all train only the head on top of a fixed recogniser):
  SFT            benchmark questions only (q_per per training species, gold)
  +recon         + one question per recorded KB fact of every training species (gold)
  +recon+kin     + recon, and kin soft targets (1-lam)gold + lam e on all gold rows
  +recon+impute  + recon, + questions for UNRECORDED attributes with target = relatives' evidence e (no gold)  <- new info
  EAPO           +recon+impute, then RL: reward (1-lam)correct + lam e (gold rows) / e (imputed rows), KL to start
Test: held-out species of seen genera, every attribute, new photos. Control: shuffled taxonomy."""
import numpy as np
def run(seed, coh=0.9, rec=0.7, q_per=2, kb_cov=0.4, lam=0.3, shuffle=False, rl_steps=150, beta=0.04):
    rng = np.random.default_rng(seed); G, S, A = 40, 5, 12
    th = np.where(rng.random((G, A)) < 0.5, coh, 1 - coh); gen = np.repeat(np.arange(G), S); N = G * S
    attr = (rng.random((N, A)) < th[gen]).astype(float); kb = rng.random((N, A)) < kb_cov
    test = [s for s in range(N) if s % S == 0]; train = [s for s in range(N) if s % S]
    def recog(s):
        g = gen[s] if rng.random() < rec else rng.integers(G); q = np.full(G, 0.3 / (G - 1)); q[g] = 0.7; return q
    tax = rng.permutation(gen) if shuffle else gen.copy()
    rec_tr = [(s, a) for s in train for a in range(A) if kb[s, a]]
    glob = np.mean([attr[s, a] for s, a in rec_tr])
    def ev(s, a):   # relatives' recorded facts only (leave-one-out), shrunk to the global rate
        rel = [t for t in train if tax[t] == tax[s] and t != s and kb[t, a]]
        return (attr[rel, a].sum() + glob) / (len(rel) + 1)
    def rows(kind):
        R = []
        for s in train:
            asked = set(a for a in rng.choice(A, q_per, replace=False) if kb[s, a])   # benchmark asks recorded facts only
            for a in range(A):
                if a in asked: R.append((s, a, attr[s, a], ev(s, a), 1.0))
                elif kind in ("recon", "kin", "impute") and kb[s, a]: R.append((s, a, attr[s, a], ev(s, a), 1.0))
                elif kind == "impute" and not kb[s, a]: R.append((s, a, np.nan, ev(s, a), 0.0))
        return R
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    def prob(w, Q, Ai): return np.clip((Q * sig(w[:, Ai]).T).sum(1), 1e-6, 1 - 1e-6)
    def grad(w, Q, Ai, coef):
        s_ = sig(w[:, Ai]).T; dp = Q * s_ * (1 - s_); gw = np.zeros_like(w)
        for a in range(A):
            m = Ai == a; gw[:, a] += (coef[m, None] * dp[m]).sum(0)
        return gw
    def data(R):
        return (np.array([recog(r[0]) for r in R]), np.array([r[1] for r in R]), np.array([r[2] for r in R]),
                np.array([r[3] for r in R]), np.array([r[4] for r in R]))
    def sft(D, lam_g, steps=600, lr=20):
        Q, Ai, Y, E, has = D; T = np.where(has > 0, (1 - lam_g) * np.nan_to_num(Y) + lam_g * E, E)
        w = np.zeros((G, A))
        for _ in range(steps):
            p = prob(w, Q, Ai); w += lr * grad(w, Q, Ai, T / p - (1 - T) / (1 - p)) / len(T)
        return w
    def rl(w0, D, lam_r, K=8, lr=5):
        Q, Ai, Y, E, has = D; w = w0.copy()
        for step in range(rl_steps):
            r_ = lam_r * min(1, step / (0.5 * rl_steps)); idx = rng.choice(len(E), 64, replace=False)
            p = prob(w, Q[idx], Ai[idx]); smp = rng.random((K, len(idx))) < p
            evr = np.where(smp, E[idx], 1 - E[idx]); cor = smp == (np.nan_to_num(Y[idx]) > 0.5)
            R = np.where(has[idx] > 0, (1 - r_) * cor + r_ * evr, evr)
            adv = R - R.mean(0); gw = np.zeros_like(w)
            for k in range(K): gw += grad(w, Q[idx], Ai[idx], adv[k] * np.where(smp[k], 1 / p, -1 / (1 - p))) / K
            gw -= beta * (w - w0) * len(idx); w += lr * gw / len(idx)
        return w
    def evaluate(w):
        Qt, At, Yt = [], [], []
        for s in test:
            for _ in range(3):
                q = recog(s)
                for a in range(A): Qt.append(q); At.append(a); Yt.append(attr[s, a])
        p = prob(w, np.array(Qt), np.array(At)); y = np.array(Yt)
        return 100 * ((p > 0.5) == (y > 0.5)).mean(), -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    oracle = 100 * np.mean([(ev(s, a) > 0.5) == (attr[s, a] > 0.5) for s in test for a in range(A)])
    Db, Dr, Di = data(rows("bench")), data(rows("recon")), data(rows("impute"))
    w_i = sft(Di, lam)
    return {"relatives' recorded facts (ceiling)": (oracle, np.nan), "SFT (benchmark questions)": evaluate(sft(Db, 0)),
            "+recon": evaluate(sft(Dr, 0)), "+recon+kin": evaluate(sft(Dr, lam)), "+recon+impute": evaluate(w_i),
            "EAPO (+recon+impute, then RL)": evaluate(rl(w_i, Di, lam)), "+recon+impute, then RL(correct)": evaluate(rl(w_i, Di, 0.0))}
if __name__ == "__main__":
    for kw, tag in [(dict(), "KB 40% complete, recognition 70%"), (dict(shuffle=True), "CONTROL shuffled taxonomy"),
                    (dict(kb_cov=0.8), "KB 80% complete"), (dict(rec=0.3), "recognition 30%"), (dict(coh=0.6), "weak genus coherence 0.6")]:
        res = [run(s, **kw) for s in range(8)]
        print(f"\n{tag}  (8 seeds; held-out species; acc %, log-loss)")
        for k in res[0]:
            a = np.array([r[k] for r in res])
            print(f"  {k:36s} {a[:,0].mean():5.1f} ± {a[:,0].std():3.1f}" + ("" if np.isnan(a[0,1]) else f"   log-loss {a[:,1].mean():.3f}"))
