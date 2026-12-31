"""Mock v7 (numpy, synthetic; mechanism check, not VLM evidence). Does RL beat matched-data SFT when the task is
deciding WHEN to transfer knowledge from relatives?
World: 40 genera x 5 species (34 seen genera, one species each held out), 12 binary attributes, complete KB for training
species. For half of the (genus, attribute) pairs the genus is coherent (0.95), for the other half not (0.6), so the genus
prior can mislead. Attributes 0-3 are also VISIBLE: the photo carries a cue of the attribute value.
Model (same for all): encoder phi = relu(W1 x); genus head q(g|x); direct head sigmoid(U[a].phi + b[a]); graph table
w[g,a]; route head pi(genus route | x, a) = sigmoid(Rr[a] + sum_g q(g|x) Rg[g,a]).
  SFT-cls          all training species, direct head + genus labels (multi-task)            test: direct head
  SFT-trace        all training species, teacher-forced genus chain                         test: chain
  SFT -> RL-graph  SFT-cls on all, then RL with the genus chain only (mock v6 method)       test: chain
  CKR-RL           SFT-cls on fold A (2 of 4 species per genus); RL on fold B = pseudo-OOD episodes (species the policy
                   has never been trained on; gold facts used only by the reward); policy samples a route, then answers;
                   reward = correct (+0.5 genus step when the genus route is taken and the genus is right);
                   failure-based curriculum (sample items in proportion to current error + 0.1)   test: route mixture
  CKR-RL, no cross-fit   same RL but on all training species after SFT on all (isolates the pseudo-OOD effect)
All methods see the same facts; SFT steps + RL steps are matched to the SFT-only budget (SFT-only gets extra steps)."""
import numpy as np
G, S, A, DIM, GS, H, VIS = 40, 5, 12, 24, 34, 64, 4
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def softmax(Z): Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); return P / P.sum(1, keepdims=True)
class Adam:
    def __init__(s, P, lr): s.P, s.lr, s.t = P, lr, 0; s.m = {k: 0 * v for k, v in P.items()}; s.v = {k: 0 * v for k, v in P.items()}
    def step(s, Gd):
        s.t += 1
        for k, g in Gd.items():
            s.m[k] = 0.9 * s.m[k] + 0.1 * g; s.v[k] = 0.999 * s.v[k] + 0.001 * g * g
            s.P[k] += s.lr * (s.m[k] / (1 - 0.9 ** s.t)) / (np.sqrt(s.v[k] / (1 - 0.999 ** s.t)) + 1e-8)
def world(seed, shuffle=False):
    rng = np.random.default_rng(seed); gen = np.repeat(np.arange(G), S); N = G * S
    coh = np.where(rng.random((G, A)) < 0.5, 0.95, 0.6); maj = rng.random((G, A)) < 0.5
    th = np.where(maj, coh, 1 - coh); attr = (rng.random((N, A)) < th[gen]).astype(float)
    proto = rng.normal(0, 1, (G, DIM)); off = rng.normal(0, 0.7, (N, DIM)); D = rng.normal(0, 1, (VIS, DIM)) / np.sqrt(DIM) * 2.5
    for a in range(VIS): off += np.outer(2 * attr[:, a] - 1, D[a])          # visible cue of attributes 0-3
    train = [s for s in range(N) if gen[s] < GS and s % S]; test = [s for s in range(N) if gen[s] < GS and s % S == 0]
    tax = gen.copy()
    if shuffle: tax[train] = rng.permutation(tax[train])
    foldA = [s for s in train if s % S in (1, 2)]; foldB = [s for s in train if s % S in (3, 4)]
    photo = lambda s: proto[gen[s]] + off[s] + rng.normal(0, 1.0, DIM)
    # 'misleading prior' test cases: gold differs from the majority of the training relatives
    relmaj = {(s, a): np.mean([attr[t, a] for t in train if gen[t] == gen[s]]) for s in test for a in range(A)}
    return dict(rng=rng, attr=attr, gen=gen, tax=tax, train=train, test=test, foldA=foldA, foldB=foldB, photo=photo, relmaj=relmaj)
def init(rng):
    return dict(W1=rng.normal(0, 1 / np.sqrt(DIM), (H, DIM)), Vg=np.zeros((G, H)), U=np.zeros((A, H)), b=np.zeros(A),
                w=np.zeros((G, A)), Rr=np.zeros(A), Rg=np.zeros((G, A)))
def fwd(P, X):
    Z = X @ P["W1"].T; phi = np.maximum(Z, 0); return Z, phi, softmax(phi @ P["Vg"].T)
def rows_of(W, species): return [(s, a) for s in species for a in range(A)]
def batch(W, R, idx):
    X = np.vstack([W["photo"](R[i][0]) for i in idx]); a = np.array([R[i][1] for i in idx])
    t = np.array([W["attr"][R[i][0], R[i][1]] for i in idx]); g = np.array([W["tax"][R[i][0]] for i in idx]); return X, a, t, g
def sft(W, species, mode, steps, bs=128, lr=0.01, P=None):
    rng = W["rng"]; P = init(rng) if P is None else P; opt = Adam(P, lr); R = rows_of(W, species)
    for _ in range(steps):
        idx = rng.choice(len(R), bs, replace=False); X, a, t, g = batch(W, R, idx); n = len(idx)
        Z, phi, q = fwd(P, X); oh = np.zeros_like(q); oh[np.arange(n), g] = 1; dS = (oh - q) / n
        Gd = {"Vg": dS.T @ phi}; dphi = dS @ P["Vg"]
        if mode == "cls":
            p = sig((phi * P["U"][a]).sum(1) + P["b"][a]); dl = (t - p) / n
            gU = np.zeros_like(P["U"]); np.add.at(gU, a, dl[:, None] * phi); gb = np.zeros(A); np.add.at(gb, a, dl)
            Gd.update(U=gU, b=gb); dphi = dphi + dl[:, None] * P["U"][a]
        else:
            p = sig(P["w"][g, a]); gw = np.zeros_like(P["w"]); np.add.at(gw, (g, a), (t - p) / n); Gd["w"] = gw
        Gd["W1"] = (dphi * (Z > 0)).T @ X; opt.step(Gd)
    return P
def route_p(P, q, a): return sig(P["Rr"][a] + (q * P["Rg"][:, a].T).sum(1))
def rl(W, species, P, steps, routes=True, curriculum=True, bs=64, K=8, lr=0.01, c_tax=0.5):
    rng = W["rng"]; P = {k: v.copy() for k, v in P.items()}; opt = Adam(P, lr); R = rows_of(W, species)
    if not routes: P["Rr"][:] = 30.0                                   # genus route always
    wts = np.ones(len(R))
    for step in range(steps):
        if curriculum and step % 100 == 0:
            X, a, t, g = batch(W, R, np.arange(len(R))); pc = predict(P, X, a)
            wts = np.abs(t - pc) + 0.1
        idx = rng.choice(len(R), bs, replace=False, p=wts / wts.sum()); X, a, t, g_true = batch(W, R, idx); n = len(idx)
        Z, phi, q = fwd(P, X); pr = route_p(P, q, a); pd = sig((phi * P["U"][a]).sum(1) + P["b"][a])
        smp = []; Rw = np.zeros((K, n))
        for k in range(K):
            rt = (rng.random(n) < pr).astype(float); gk = (q.cumsum(1) > rng.random((n, 1))).argmax(1)
            pg = sig(P["w"][gk, a]); py = np.where(rt > 0, pg, pd); y = (rng.random(n) < py).astype(float)
            Rw[k] = (y == t) + c_tax * rt * (gk == g_true); smp.append((rt, gk, pg, y))
        adv = Rw - Rw.mean(0)
        Gd = {k: np.zeros_like(v) for k, v in P.items()}; dS = np.zeros_like(q); dphi = np.zeros_like(phi)
        for k, (rt, gk, pg, y) in enumerate(smp):
            c = adv[k] / (K * n)
            if routes:
                dr = c * (rt - pr); np.add.at(Gd["Rr"], a, dr); np.add.at(Gd["Rg"].T, a, dr[:, None] * q)
            oh = np.zeros_like(q); oh[np.arange(n), gk] = 1; dS += (c * rt)[:, None] * (oh - q)
            np.add.at(Gd["w"], (gk, a), c * rt * (y - pg))
            dd = c * (1 - rt) * (y - pd); np.add.at(Gd["U"], a, dd[:, None] * phi); np.add.at(Gd["b"], a, dd)
            dphi += dd[:, None] * P["U"][a]
        Gd["Vg"] = dS.T @ phi; dphi += dS @ P["Vg"]; Gd["W1"] = (dphi * (Z > 0)).T @ X
        if not routes: Gd["Rr"][:] = 0; Gd["Rg"][:] = 0
        opt.step(Gd)
    return P
def predict(P, X, a, mode="mix"):
    Z, phi, q = fwd(P, X); pd = sig((phi * P["U"][a]).sum(1) + P["b"][a]); pg = (q * sig(P["w"][:, a]).T).sum(1)
    if mode == "cls": return pd
    if mode == "trace": return pg
    pr = route_p(P, q, a); return pr * pg + (1 - pr) * pd
def evaluate(W, P, mode):
    R = [(s, a) for s in W["test"] for a in range(A)] * 3; X, a, t, _ = batch(W, R, np.arange(len(R)))
    p = predict(P, X, a, mode); ok = (p > 0.5) == (t > 0.5)
    mis = np.array([(W["relmaj"][(s, aa)] > 0.5) != (W["attr"][s, aa] > 0.5) for s, aa in R])
    vis = a < VIS
    return [100 * ok.mean(), 100 * ok[mis & vis].mean(), 100 * ok[mis & ~vis].mean(), 100 * ok[~mis].mean()]
def methods(W):
    T = 3000; out = {}
    Pc = sft(W, W["train"], "cls", T); out["SFT-cls (all species)"] = evaluate(W, Pc, "cls")
    out["SFT-trace (all species)"] = evaluate(W, sft(W, W["train"], "trace", T), "trace")
    Ph = sft(W, W["train"], "cls", T // 2)
    out["SFT -> RL-graph (genus chain only)"] = evaluate(W, rl(W, W["train"], Ph, T // 2, routes=False, curriculum=False), "trace")
    out["CKR-RL, no cross-fit"] = evaluate(W, rl(W, W["train"], Ph, T // 2), "mix")
    PA = sft(W, W["foldA"], "cls", T // 2)
    out["CKR-RL (pseudo-OOD, routes, curriculum)"] = evaluate(W, rl(W, W["foldB"], PA, T // 2), "mix")
    out["CKR-RL without curriculum"] = evaluate(W, rl(W, W["foldB"], PA, T // 2, curriculum=False), "mix")
    out["CKR-RL without routes"] = evaluate(W, rl(W, W["foldB"], PA, T // 2, routes=False), "trace")
    return out
if __name__ == "__main__":
    for wk, tag in [(dict(), "world: half the genus priors mislead, 4 visible attributes"), (dict(shuffle=True), "CONTROL shuffled taxonomy")]:
        res = {}
        for seed in range(5):
            for k, v in methods(world(seed, **wk)).items(): res.setdefault(k, []).append(v)
        print(f"\n{tag}  (5 seeds; held-out species)", flush=True)
        print(f"  {'method':42s} {'all':>11s} {'mislead+visible':>16s} {'mislead+hidden':>15s} {'prior right':>12s}")
        for k, v in res.items():
            v = np.array(v); m = v.mean(0); s = v.std(0)
            print(f"  {k:42s} {m[0]:5.1f}±{s[0]:3.1f} {m[1]:12.1f} {m[2]:15.1f} {m[3]:12.1f}", flush=True)
