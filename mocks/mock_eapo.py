"""Mock test of EAPO on synthetic data (numpy only, seconds on CPU). NOT evidence about VLMs: it checks that the
mechanism (relatives' leave-one-out evidence -> soft SFT target -> evidence-smoothed RL reward with KL to SFT) does what it
should under controlled conditions, and that the shuffled-taxonomy control removes the gain.
World: genera of 5 species; binary attributes; a species' attribute ~ Bernoulli(theta_genus) (coherence c controls how
strongly genus predicts attributes). 'Image' = genus prototype + species offset + noise. Training species have few labelled
items (sparse, as in the benchmark); test = held-out species of seen genera + species of unseen genera.
Model: per-attribute logistic head on fixed random ReLU features of the image (a stand-in for a frozen encoder + LoRA head)."""
import numpy as np, sys
def run(seed, coh=0.9, lam=0.3, shuffle=False, rl_steps=300, beta=0.04, cw=0.0, n_img=2, n_att=3):
    rng = np.random.default_rng(seed)
    G, S, A, DIM, H = 40, 5, 8, 32, 256
    th = np.where(rng.random((G, A)) < 0.5, coh, 1 - coh)          # genus tendency per attribute
    sp_g = np.repeat(np.arange(G), S); N = G * S
    attr = (rng.random((N, A)) < th[sp_g]).astype(float)            # species attributes
    proto = rng.normal(0, 1, (G, DIM)); off = rng.normal(0, 0.6, (N, DIM))
    unseen_g = set(range(G - 6, G))
    test_sp = [s for s in range(N) if sp_g[s] in unseen_g or s % S == 0]
    train_sp = [s for s in range(N) if s not in set(test_sp)]
    W0 = rng.normal(0, 1 / np.sqrt(DIM), (DIM, H))
    feat = lambda X: np.maximum(X @ W0, 0) / np.sqrt(H)
    def images(s, k): return proto[sp_g[s]] + off[s] + rng.normal(0, 0.8, (k, DIM))
    # sparse supervision: each training species has 2 images, each labelled for 3 random attributes
    rows = []
    for s in train_sp:
        for x in images(s, n_img):
            for a in rng.choice(A, n_att, replace=False): rows.append((x, a, attr[s, a], s))
    X = feat(np.array([r[0] for r in rows])); Aix = np.array([r[1] for r in rows]); Y = np.array([r[2] for r in rows])
    Sp = np.array([r[3] for r in rows])
    # relatives' evidence, leave-one-out over training species, genus -> global shrinkage (a_g = 1)
    gl = attr[train_sp].mean(0); g_of = sp_g.copy()
    if shuffle: g_of = rng.permutation(sp_g)                         # control: random 'genera'
    def ev(s, a):
        rel = [t for t in train_sp if g_of[t] == g_of[s] and t != s]
        return (attr[rel, a].sum() + 1.0 * gl[a]) / (len(rel) + 1.0)
    E = np.array([ev(s, a) for s, a in zip(Sp, Aix)])
    def p_yes(W, X, Aix): return np.clip(1 / (1 + np.exp(-np.clip((X * W[:, Aix].T).sum(1), -30, 30))), 1e-6, 1 - 1e-6)
    def sft(target, epochs=400, lr=0.5):
        W = np.zeros((H, A))
        for _ in range(epochs):
            g = p_yes(W, X, Aix) - target                          # grad of cross-entropy H(target, p) w.r.t. logit
            for a in range(A):
                m = Aix == a; W[:, a] -= lr * X[m].T @ g[m] / len(Y)
        return W
    def rl(W, lam_r):
        Wr = W.copy(); W = W.copy(); K = 8
        for step in range(rl_steps):
            r_ = min(1.0, step / (0.5 * rl_steps)) * lam_r              # smooth ramp of the evidence weight
            idx = rng.choice(len(Y), 64, replace=False); p = p_yes(W, X[idx], Aix[idx]); pr = p_yes(Wr, X[idx], Aix[idx])
            smp = rng.random((K, len(idx))) < p                        # 8 sampled answers per question
            acc = (smp == (Y[idx] > 0.5)).astype(float)
            evp = np.where(smp, E[idx], 1 - E[idx])
            R = (1 - r_) * acc + r_ * evp
            adv = R - R.mean(0)                                          # Dr.GRPO: group mean baseline, no std scaling
            dlogit = (adv * (smp - p)).mean(0)                           # policy gradient wrt logit of 'yes'
            dlogit -= beta * (np.log(p / pr) - np.log((1 - p) / (1 - pr)))  # pull toward the reference (SFT) policy
            for a in range(A):
                m = Aix[idx] == a; W[:, a] += 0.5 * X[idx][m].T @ dlogit[m] / len(idx)
        return W
    # test: new images of held-out species, every attribute
    seen = [s for s in test_sp if sp_g[s] not in unseen_g]; unseen = [s for s in test_sp if sp_g[s] in unseen_g]
    def acc(W, sps):
        Xt = []; At = []; Yt = []
        for s in sps:
            for x in images(s, 4):
                for a in range(A): Xt.append(x); At.append(a); Yt.append(attr[s, a])
        p = p_yes(W, feat(np.array(Xt)), np.array(At)); y = np.array(Yt)
        return 100 * ((p > 0.5) == (y > 0.5)).mean(), -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    W_sft = sft(Y); W_kin = sft((1 - lam) * Y + lam * E)
    out = {}
    for name, W in [("SFT", W_sft), ("kin-SFT", W_kin), ("SFT->RL(acc)", rl(W_sft, 0.0)),
                    ("kin-SFT->RL(acc)", rl(W_kin, 0.0)), ("EAPO kin->RL(ev)", rl(W_kin, lam))]:
        out[name] = (acc(W, seen), acc(W, unseen))
    return out
if __name__ == "__main__":
    for coh, shuf, ni, na, tag in [(0.9, False, 2, 3, "dense"), (0.9, False, 1, 1, "sparse"), (0.9, True, 1, 1, "sparse SHUFFLED"),
                                   (0.7, False, 1, 1, "sparse"), (0.5, False, 1, 1, "sparse")]:
        res = [run(s, coh=coh, shuffle=shuf, n_img=ni, n_att=na) for s in range(8)]
        print(f"\ncoherence {coh}  labels {tag}  (8 seeds; test = new images of held-out species; acc %, log-loss)")
        print(f"{'method':18s} {'seen-genus acc':>15s} {'logloss':>8s} {'unseen-genus acc':>17s} {'logloss':>8s}")
        for k in res[0]:
            a = np.array([[r[k][0][0], r[k][0][1], r[k][1][0], r[k][1][1]] for r in res])
            print(f"{k:18s} {a[:,0].mean():9.1f}±{a[:,0].std():4.1f} {a[:,1].mean():8.3f} {a[:,2].mean():11.1f}±{a[:,2].std():4.1f} {a[:,3].mean():8.3f}")
