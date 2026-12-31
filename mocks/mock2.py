"""Mock test of EAPO (numpy, CPU, seconds). Synthetic data only: a check of the mechanism, not evidence about VLMs.
World: G genera x 5 species, A binary attributes; species attribute ~ Bernoulli(theta_genus,a) with coherence c.
Knowledge base (KB): attributes of all training species (like the plant facts). Questions: each training species has only
q_per labelled (attribute) questions -- most of the KB is never asked about (as in the benchmark).
Model: recogniser q(g|image) (accuracy rec) feeding a head  p(yes|image,a) = sum_g q(g|image) sigmoid(w[g,a]).
Training changes only the head (like LoRA on a frozen encoder). Test: held-out species of seen genera, all attributes.
Methods: SFT (gold), kin-SFT (target (1-lam) gold + lam e(x), e = leave-one-out relatives' KB mean), RL from each with
Dr.GRPO-style group baseline + KL to the start policy, and EAPO = kin-SFT then RL with reward (1-lam) correct + lam e[answer].
Control: shuffled taxonomy (relatives = random species)."""
import numpy as np
def run(seed, coh=0.9, rec=0.7, q_per=2, lam=0.3, shuffle=False, rl_steps=200, beta=0.04):
    rng = np.random.default_rng(seed); G, S, A = 40, 5, 12
    th = np.where(rng.random((G, A)) < 0.5, coh, 1 - coh); gen = np.repeat(np.arange(G), S); N = G * S
    attr = (rng.random((N, A)) < th[gen]).astype(float)
    test = [s for s in range(N) if s % S == 0]; train = [s for s in range(N) if s % S]
    def recog(s):   # genus posterior from one photo: right genus with prob rec, else a random wrong one; soft
        g = gen[s] if rng.random() < rec else rng.integers(G)
        q = np.full(G, 0.3 / (G - 1)); q[g] = 0.7; return q
    tax = gen.copy()
    if shuffle: tax = rng.permutation(gen)
    glob = attr[train].mean(0)
    def ev(s, a):
        rel = [t for t in train if tax[t] == tax[s] and t != s]
        return (attr[rel, a].sum() + glob[a]) / (len(rel) + 1)
    rows = [(recog(s), a, attr[s, a], ev(s, a)) for s in train for a in rng.choice(A, q_per, replace=False)]
    Q = np.array([r[0] for r in rows]); Ai = np.array([r[1] for r in rows]); Y = np.array([r[2] for r in rows]); E = np.array([r[3] for r in rows])
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    def prob(w, Q, Ai): return np.clip((Q * sig(w[:, Ai]).T).sum(1), 1e-6, 1 - 1e-6)
    def grad_logp(w, Q, Ai, yes):   # d log p(answer) / d w  (answer yes/no), shape (G, A) accumulated
        p = prob(w, Q, Ai); s_ = sig(w[:, Ai]).T; dp = Q * s_ * (1 - s_)          # dp/dw[g, a_i]
        coef = np.where(yes, 1 / p, -1 / (1 - p))
        gw = np.zeros_like(w)
        for a in range(A):
            m = Ai == a; gw[:, a] += (coef[m, None] * dp[m]).sum(0)
        return gw
    def sft(target, steps=600, lr=0.5):
        w = np.zeros((G, A))
        for _ in range(steps):   # cross-entropy H(target, p): target*dlogp(yes) + (1-target)*dlogp(no)
            p = prob(w, Q, Ai); s_ = sig(w[:, Ai]).T; dp = Q * s_ * (1 - s_)
            coef = target / p - (1 - target) / (1 - p); gw = np.zeros_like(w)
            for a in range(A):
                m = Ai == a; gw[:, a] += (coef[m, None] * dp[m]).sum(0)
            w += lr * gw / len(Y)
        return w
    def rl(w0, lam_r, K=8, lr=0.5):
        w = w0.copy()
        for step in range(rl_steps):
            r_ = lam_r * min(1, step / (0.5 * rl_steps)); idx = rng.choice(len(Y), 64, replace=False)
            p = prob(w, Q[idx], Ai[idx]); smp = rng.random((K, len(idx))) < p
            R = (1 - r_) * (smp == (Y[idx] > 0.5)) + r_ * np.where(smp, E[idx], 1 - E[idx])
            adv = R - R.mean(0); gw = np.zeros_like(w)
            for k in range(K):
                gy = grad_logp(w, Q[idx], Ai[idx], smp[k])
                # per-sample weights: recompute with advantage (sum over items of adv * dlogp)
                p_ = prob(w, Q[idx], Ai[idx]); s_ = sig(w[:, Ai[idx]]).T; dp = Q[idx] * s_ * (1 - s_)
                coef = adv[k] * np.where(smp[k], 1 / p_, -1 / (1 - p_))
                for a in range(A):
                    m = Ai[idx] == a; gw[:, a] += (coef[m, None] * dp[m]).sum(0) / K
            gw -= beta * (w - w0) * len(idx)   # KL-style pull toward the start (SFT) policy
            w += lr * gw / len(idx)
        return w
    def evaluate(w):
        Qt = []; At = []; Yt = []
        for s in test:
            for _ in range(3):
                q = recog(s)
                for a in range(A): Qt.append(q); At.append(a); Yt.append(attr[s, a])
        p = prob(w, np.array(Qt), np.array(At)); y = np.array(Yt)
        return 100 * ((p > 0.5) == (y > 0.5)).mean(), -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    oracle = 100 * np.mean([(ev(s, a) > 0.5) == (attr[s, a] > 0.5) for s in test for a in range(A)])
    w_s = sft(Y); w_k = sft((1 - lam) * Y + lam * E)
    return {"relatives, true genus (ceiling)": (oracle, np.nan), "SFT": evaluate(w_s), "kin-SFT": evaluate(w_k),
            "SFT -> RL(correct)": evaluate(rl(w_s, 0.0)), "kin-SFT -> RL(correct)": evaluate(rl(w_k, 0.0)),
            "EAPO: kin-SFT -> RL(evidence)": evaluate(rl(w_k, lam))}
if __name__ == "__main__":
    for kw, tag in [(dict(), "default: coherence 0.9, recognition 70%, 2 questions/species"),
                    (dict(shuffle=True), "CONTROL: shuffled taxonomy"),
                    (dict(rec=0.3), "poor recognition 30%"),
                    (dict(q_per=12), "dense questions: every attribute asked"),
                    (dict(coh=0.6), "weak genus coherence 0.6")]:
        res = [run(s, **kw) for s in range(10)]
        print(f"\n{tag}   (10 seeds; held-out species; accuracy % and log-loss)")
        for k in res[0]:
            a = np.array([r[k] for r in res])
            print(f"  {k:32s} {a[:,0].mean():5.1f} ± {a[:,0].std():3.1f}   " + ("" if np.isnan(a[0, 1]) else f"log-loss {a[:,1].mean():.3f}"))
