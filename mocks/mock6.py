"""Mock v6 (numpy, synthetic; mechanism check, not VLM evidence). Fair SFT-vs-RL test on the SAME data and model.
Model: shared encoder phi(x) = relu(W1 x) (learned) with three heads
   genus head  q(g | x) = softmax(Vg phi)
   direct head p(yes | x, a) = sigmoid(U[a] . phi + b[a])            <- 'classification' answer
   graph table w[g, a]: chain answer p(yes | x, a) = sum_g q(g|x) sigmoid(w[g, a])   <- 'reconstructed graph' answer
Data (identical for all methods): benchmark + reconstruction (recorded facts) + imputation (relatives' evidence) questions
on training photos, and genus labels of training photos.
  SFT-cls     cross-entropy on the direct head for every question + genus cross-entropy (multi-task); test: direct head
  SFT-trace   teacher-forced chain: genus cross-entropy + w[true genus, a] fit to the answer target; test: chain
  RL-graph    on-policy chain: sample g ~ q, y ~ sigmoid(w[g,a]); reward = answer (gold / evidence) + c_tax [g = true genus];
              group-relative policy gradient into Vg, W1 and w; test: chain
  SFT-cls -> RL-graph  RL starting from the SFT-cls encoder and genus head
World: 40 genera x 5 species, 12 binary attributes (coherence 0.9), KB 40% complete; 34 seen genera with one species held
out; photos = genus prototype + species offset + noise."""
import numpy as np
G, S, A, DIM, GS, H = 40, 5, 12, 24, 34, 64
class Adam:
    def __init__(s, P, lr): s.P, s.lr, s.m, s.v, s.t = P, lr, {k: 0 * v for k, v in P.items()}, {k: 0 * v for k, v in P.items()}, 0
    def step(s, Gd):   # gradient ASCENT on the objective
        s.t += 1
        for k, g in Gd.items():
            s.m[k] = 0.9 * s.m[k] + 0.1 * g; s.v[k] = 0.999 * s.v[k] + 0.001 * g * g
            s.P[k] += s.lr * (s.m[k] / (1 - 0.9 ** s.t)) / (np.sqrt(s.v[k] / (1 - 0.999 ** s.t)) + 1e-8)
def world(seed, coh=0.9, kb_cov=0.4, shuffle=False, gold_only=False):
    rng = np.random.default_rng(seed)
    th = np.where(rng.random((G, A)) < 0.5, coh, 1 - coh); gen = np.repeat(np.arange(G), S); N = G * S
    attr = (rng.random((N, A)) < th[gen]).astype(float); kb = rng.random((N, A)) < kb_cov
    proto = rng.normal(0, 1, (G, DIM)); off = rng.normal(0, 0.7, (N, DIM))
    train = [s for s in range(N) if gen[s] < GS and s % S]; test = [s for s in range(N) if gen[s] < GS and s % S == 0]
    tax = gen.copy()
    if shuffle: tax[train] = rng.permutation(tax[train])
    rec = [(s, a) for s in train for a in range(A) if kb[s, a]]; glob = np.mean([attr[s, a] for s, a in rec])
    def ev(s, a):
        rel = [t for t in train if tax[t] == tax[s] and t != s and kb[t, a]]; return (attr[rel, a].sum() + glob) / (len(rel) + 1)
    rows = [(s, a, attr[s, a] if kb[s, a] else ev(s, a)) for s in train for a in range(A)]   # recon (gold) + impute (soft)
    if gold_only: rows = [(s, a, attr[s, a]) for s in train for a in range(A) if kb[s, a]]  # recorded facts only, no taxonomy used
    photo = lambda s, k: proto[gen[s]] + off[s] + rng.normal(0, 1.0, (k, DIM))
    return dict(rng=rng, attr=attr, gen=gen, tax=tax, train=train, test=test, rows=rows, photo=photo)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def softmax(Z): Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); return P / P.sum(1, keepdims=True)
def init(rng):
    return dict(W1=rng.normal(0, 1 / np.sqrt(DIM), (H, DIM)), Vg=np.zeros((G, H)), U=np.zeros((A, H)), b=np.zeros(A), w=np.zeros((G, A)))
def batch(W, idx, n_img=1):
    rng, rows, photo, tax = W["rng"], W["rows"], W["photo"], W["tax"]
    X = np.vstack([photo(rows[i][0], 1) for i in idx]); a = np.array([rows[i][1] for i in idx])
    t = np.array([rows[i][2] for i in idx]); g = np.array([tax[rows[i][0]] for i in idx]); return X, a, t, g
def fwd(P, X):
    Z = X @ P["W1"].T; phi = np.maximum(Z, 0); return Z, phi, softmax(phi @ P["Vg"].T)
def back_phi(P, X, Z, dphi):
    return {"W1": ((dphi * (Z > 0)).T @ X)}
def sft(W, mode, steps=1500, bs=128, lr=0.01, tax_w=1.0):
    P = init(W["rng"]); opt = Adam(P, lr); rng = W["rng"]
    for _ in range(steps):
        idx = rng.choice(len(W["rows"]), bs, replace=False); X, a, t, g = batch(W, idx); n = len(idx)
        Z, phi, q = fwd(P, X); oh = np.zeros_like(q); oh[np.arange(n), g] = 1
        dS = tax_w * (oh - q) / n; Gd = {"Vg": dS.T @ phi}; dphi = dS @ P["Vg"]          # genus cross-entropy (ascent on log-lik)
        if mode == "cls":
            p = sig((phi * P["U"][a]).sum(1) + P["b"][a]); dl = (t - p) / n
            gU = np.zeros_like(P["U"]); np.add.at(gU, a, dl[:, None] * phi); gb = np.zeros(A); np.add.at(gb, a, dl)
            Gd.update(U=gU, b=gb); dphi = dphi + dl[:, None] * P["U"][a]
        else:   # trace: teacher-forced w[true genus, a]
            p = sig(P["w"][g, a]); gw = np.zeros_like(P["w"]); np.add.at(gw, (g, a), (t - p) / n); Gd["w"] = gw
        Gd.update(back_phi(P, X, Z, dphi)); opt.step(Gd)
    return P
def rl(W, P=None, steps=1500, bs=64, K=8, lr=0.01, c_tax=0.5):
    P = init(W["rng"]) if P is None else {k: v.copy() for k, v in P.items()}; opt = Adam(P, lr); rng = W["rng"]
    for step in range(steps):
        ramp = min(1.0, step / (0.3 * steps))
        idx = rng.choice(len(W["rows"]), bs, replace=False); X, a, t, g_true = batch(W, idx); n = len(idx)
        Z, phi, q = fwd(P, X); dS = np.zeros_like(q); gw = np.zeros_like(P["w"]); R = np.zeros((K, n)); smp = []
        for k in range(K):
            gk = (q.cumsum(1) > rng.random((n, 1))).argmax(1); pk = sig(P["w"][gk, a]); yk = (rng.random(n) < pk).astype(float)
            R[k] = np.where(yk > 0, t, 1 - t) + ramp * c_tax * (gk == g_true); smp.append((gk, pk, yk))
        adv = R - R.mean(0)
        for k, (gk, pk, yk) in enumerate(smp):
            oh = np.zeros_like(q); oh[np.arange(n), gk] = 1; dS += adv[k][:, None] * (oh - q) / (K * n)
            np.add.at(gw, (gk, a), adv[k] * (yk - pk) / (K * n))
        Gd = {"Vg": dS.T @ phi, "w": gw}; Gd.update(back_phi(P, X, Z, dS @ P["Vg"])); opt.step(Gd)
    return P
def evaluate(W, P, mode):
    attr, gen, photo = W["attr"], W["gen"], W["photo"]; sp = np.repeat(W["test"], 3)
    X = np.vstack([photo(s, 1) for s in sp]); Z, phi, q = fwd(P, X)
    p = sig(phi @ P["U"].T + P["b"]) if mode == "cls" else q @ sig(P["w"])
    return 100 * np.mean((p > 0.5) == (attr[sp] > 0.5)), 100 * np.mean(q.argmax(1) == gen[sp])
if __name__ == "__main__":
    import sys
    for wk, tag in [(dict(), "KB 40%, coherence 0.9"), (dict(shuffle=True), "CONTROL shuffled taxonomy")]:
        res = {}
        for seed in range(6):
            W = world(seed, **wk)
            Pc = sft(W, "cls"); res.setdefault("SFT-cls (classification)", []).append(evaluate(W, Pc, "cls"))
            Pt = sft(W, "trace"); res.setdefault("SFT-trace (teacher-forced chain)", []).append(evaluate(W, Pt, "trace"))
            res.setdefault("RL-graph (from scratch)", []).append(evaluate(W, rl(W), "trace"))
            res.setdefault("SFT-cls -> RL-graph", []).append(evaluate(W, rl(W, Pc), "trace"))
            WL = world(seed, gold_only=True, **wk)
            res.setdefault("SFT-cls, recorded facts only, no genus", []).append(evaluate(WL, sft(WL, "cls", tax_w=0.0), "cls"))
            res.setdefault("RL-latent: own groups, no taxonomy", []).append(evaluate(WL, rl(WL, c_tax=0.0), "trace"))
        print(f"\n{tag}  (6 seeds; held-out species of seen genera)", flush=True)
        for k, v in res.items():
            v = np.array(v); print(f"  {k:34s} acc {v[:,0].mean():5.1f} ± {v[:,0].std():3.1f}   genus recog. {v[:,1].mean():5.1f}", flush=True)
