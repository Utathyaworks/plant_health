"""Mock v8 (numpy, synthetic; mechanism check, not VLM evidence): CRPO vs matched-data SFT.
World: 8 families x 5 genera x 5 species; genus attribute tendencies inherit the family tendency (prob 0.7) or are random;
species attribute ~ Bernoulli(theta_genus) (coherence 0.9); KB 40% complete; 34 seen genera (one species each held out).
Model as mock v6: encoder phi, genus head q(g|x), direct head, graph table w[g,a]; chain answer = sum_g q(g) sigmoid(w[g,a]).
Frozen knowledge critic (reconstruction of the training KB): genus profile m[g,a] = smoothed mean of the recorded facts of
the genus's training species. Contrastive process score of a sampled genus g for plant s asking attribute a:
   agree(g) = mean over the plant's OTHER recorded facts b != a of [round(m[g,b]) == fact]   (answer not leaked)
   C = agree(g) - max_{g' hard negative} agree(g')   (hard negatives: the 3 genera of other families closest to g), in [-1,1]
Taxonomy process score T = 1 (right genus), 0.5 (right family), 0 otherwise.
Methods (same rows = benchmark + reconstruction + imputation, same genus labels, same model):
  SFT-cls; SFT-trace (reconstruction + taxonomy, teacher-forced chain);
  contrastive SFT = SFT-trace whose genus target is softened toward genera with high critic agreement (same signal, no RL);
  SFT-trace -> GRPO (answer reward); -> failure-focused GRPO (curriculum 80% errors / 20% replay);
  -> CRPO: answer + 0.3 C + 0.1 T, failure-focused curriculum with replay; CRPO with shuffled evidence (critic built on a
  shuffled taxonomy)."""
import numpy as np, mock6 as M6
G, S, A, DIM, GS, F = 40, 5, 12, 24, 34, 8
def world(seed, coh=0.9, kb_cov=0.4):
    rng = np.random.default_rng(seed); gen = np.repeat(np.arange(G), S); N = G * S; fam_of_g = np.arange(G) // (G // F)
    fth = rng.random((F, A)) < 0.5; gth = np.where(rng.random((G, A)) < 0.7, fth[fam_of_g], rng.random((G, A)) < 0.5)
    th = np.where(gth, coh, 1 - coh); attr = (rng.random((N, A)) < th[gen]).astype(float); kb = rng.random((N, A)) < kb_cov
    proto_f = rng.normal(0, 1, (F, DIM)); proto = proto_f[fam_of_g] * 0.7 + rng.normal(0, 0.7, (G, DIM))
    off = rng.normal(0, 0.7, (N, DIM))
    train = [s for s in range(N) if gen[s] < GS and s % S]; test = [s for s in range(N) if gen[s] < GS and s % S == 0]
    rec = [(s, a) for s in train for a in range(A) if kb[s, a]]; glob = np.mean([attr[s, a] for s, a in rec])
    def ev(s, a):
        rel = [t for t in train if gen[t] == gen[s] and t != s and kb[t, a]]; return (attr[rel, a].sum() + glob) / (len(rel) + 1)
    rows = [(s, a, attr[s, a] if kb[s, a] else ev(s, a)) for s in train for a in range(A)]
    photo = lambda s, k=1: proto[gen[s]] + off[s] + rng.normal(0, 1.0, (k, DIM))
    return dict(rng=rng, attr=attr, gen=gen, tax=gen.copy(), fam=fam_of_g, kb=kb, train=train, test=test, rows=rows, photo=photo)
def critic(W, shuffle=False):
    rng, attr, kb, train = W["rng"], W["attr"], W["kb"], W["train"]
    lab = W["gen"].copy()
    if shuffle: lab[train] = rng.permutation(lab[train])
    m = np.full((G, A), 0.5)
    for g in range(GS):
        for a in range(A):
            v = [attr[t, a] for t in train if lab[t] == g and kb[t, a]]; m[g, a] = (sum(v) + 0.5) / (len(v) + 1)
    rnd = (m > 0.5).astype(float)
    def agree(s, a):   # agreement of every genus profile with plant s's other recorded facts -> vector over genera
        b = [x for x in range(A) if x != a and kb[s, x]]
        if not b: return np.full(G, 0.5)
        return (rnd[:, b] == attr[s, b]).mean(1)
    neg = np.zeros((G, 3), int)
    for g in range(G):
        d = ((m - m[g]) ** 2).sum(1); d[W["fam"] == W["fam"][g]] = np.inf; neg[g] = np.argsort(d)[:3]
    return agree, neg
def sft_contrastive(W, agree, steps=1500, bs=128, lr=0.01, kappa=6.0, mix=0.5):
    """SFT-trace with a critic-softened genus target: (1-mix) onehot(true genus) + mix softmax(kappa * agree)."""
    rng = W["rng"]; P = M6.init(rng); opt = M6.Adam(P, lr); R = W["rows"]
    for _ in range(steps):
        idx = rng.choice(len(R), bs, replace=False); X, a, t, g = M6.batch(W, idx); n = len(idx)
        Z, phi, q = M6.fwd(P, X); oh = np.zeros_like(q); oh[np.arange(n), g] = 1
        soft = np.array([np.exp(kappa * agree(R[i][0], R[i][1])) for i in idx]); soft /= soft.sum(1, keepdims=True)
        tgt = (1 - mix) * oh + mix * soft; dS = (tgt - q) / n
        p = M6.sig(P["w"][g, a]); gw = np.zeros_like(P["w"]); np.add.at(gw, (g, a), (t - p) / n)
        opt.step({"Vg": dS.T @ phi, "w": gw, "W1": ((dS @ P["Vg"]) * (Z > 0)).T @ X})
    return P
def rl(W, P, agree=None, neg=None, steps=1500, bs=64, K=8, lr=0.01, lam=0.3, mu=0.1, curriculum=False):
    rng = W["rng"]; P = {k: v.copy() for k, v in P.items()}; opt = M6.Adam(P, lr); R = W["rows"]; fam = W["fam"]
    wts = np.ones(len(R))
    for step in range(steps):
        if curriculum and step % 100 == 0:
            X, a, t, g = M6.batch(W, np.arange(len(R))); Z, phi, q = M6.fwd(P, X); pc = (q * M6.sig(P["w"][:, a]).T).sum(1)
            err = np.abs(t - pc) > 0.5; wts = np.where(err, 0.8 / max(err.sum(), 1), 0.2 / max((~err).sum(), 1))
        idx = rng.choice(len(R), bs, replace=False, p=wts / wts.sum()); X, a, t, g_true = M6.batch(W, idx); n = len(idx)
        Z, phi, q = M6.fwd(P, X); Rw = np.zeros((K, n)); smp = []
        ag = np.array([agree(R[i][0], R[i][1]) for i in idx]) if agree else None
        for k in range(K):
            gk = (q.cumsum(1) > rng.random((n, 1))).argmax(1); pk = M6.sig(P["w"][gk, a]); yk = (rng.random(n) < pk).astype(float)
            r = np.where(yk > 0, t, 1 - t)
            if agree:
                C = ag[np.arange(n), gk] - ag[np.arange(n)[:, None], neg[gk]].max(1)
                T = np.where(gk == g_true, 1.0, np.where(fam[gk] == fam[g_true], 0.5, 0.0))
                r = r + lam * C + mu * T
            Rw[k] = r; smp.append((gk, pk, yk))
        adv = Rw - Rw.mean(0); dS = np.zeros_like(q); gw = np.zeros_like(P["w"])
        for k, (gk, pk, yk) in enumerate(smp):
            oh = np.zeros_like(q); oh[np.arange(n), gk] = 1; dS += adv[k][:, None] * (oh - q) / (K * n)
            np.add.at(gw, (gk, a), adv[k] * (yk - pk) / (K * n))
        opt.step({"Vg": dS.T @ phi, "w": gw, "W1": ((dS @ P["Vg"]) * (Z > 0)).T @ X})
    return P
def methods(W):
    out = {}; agree, neg = critic(W); agree_s, neg_s = critic(W, shuffle=True)
    out["SFT-cls"] = M6.evaluate(W, M6.sft(W, "cls", steps=3000), "cls")
    out["SFT-trace (reconstruction + taxonomy)"] = M6.evaluate(W, M6.sft(W, "trace", steps=3000), "trace")
    out["contrastive SFT (critic as soft genus target)"] = M6.evaluate(W, sft_contrastive(W, agree, steps=3000), "trace")
    Pt = M6.sft(W, "trace", steps=1500)
    out["SFT-trace -> GRPO"] = M6.evaluate(W, rl(W, Pt), "trace")
    out["SFT-trace -> failure-focused GRPO"] = M6.evaluate(W, rl(W, Pt, curriculum=True), "trace")
    out["SFT-trace -> CRPO"] = M6.evaluate(W, rl(W, Pt, agree, neg, curriculum=True), "trace")
    out["SFT-trace -> CRPO, shuffled evidence"] = M6.evaluate(W, rl(W, Pt, agree_s, neg_s, curriculum=True), "trace")
    return out
if __name__ == "__main__":
    res = {}
    for seed in range(6):
        for k, v in methods(world(seed)).items(): res.setdefault(k, []).append(v)
    print("mock v8 (6 seeds; held-out species of seen genera; matched data; SFT-only methods get 3000 steps, SFT+RL 1500+1500)")
    for k, v in res.items():
        v = np.array(v); print(f"  {k:46s} acc {v[:,0].mean():5.1f} ± {v[:,0].std():3.1f}   genus recog. {v[:,1].mean():5.1f}", flush=True)
