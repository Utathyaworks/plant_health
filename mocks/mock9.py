"""Mock v9 (numpy, synthetic): transfer-reward RL for selecting compact transferable knowledge under a budget.
World: 40 genera x 5 species, 12 attributes; attribute a has a global transferability tau_a (coherence 0.95 for 4 attributes,
0.75 for 4, 0.55 for 4) plus per-genus noise; KB complete for training species. 34 seen genera: 4 training + 1 test species.
Episode (training only): genus g, support = 3 of its training species, query D = the 4th (facts hidden from support).
Candidates: one summary per attribute, value = support majority, confidence = support agreement (1, 2/3).
Policy picks K = 4 summaries. Frozen evaluator: for chosen a, P(D has majority value) = smoothed support mean; else the
global rate. Transfer reward = mean log-likelihood gain on D's facts over the no-knowledge evaluator.
Selectors (all see the same features: attribute id one-hot, support agreement, support size):
  random | most-confident (support agreement, ties random) | transfer-RL (REINFORCE, Plackett-Luce over scores, group
  baseline) | supervised usefulness (regress each summary's own log-lik gain, same episodes) | oracle (true test gain)
Test: real held-out species of seen genera, support = all 4 training species of its genus; accuracy of the evaluator over
ALL 12 attributes (non-selected answered by the global rate) and log-lik gain."""
import numpy as np
G, S, A, GS, K = 40, 5, 12, 34, 4
def world(seed):
    rng = np.random.default_rng(seed); gen = np.repeat(np.arange(G), S)
    tau = np.repeat([0.95, 0.75, 0.55], 4); rng.shuffle(tau)
    coh = np.clip(tau + rng.normal(0, 0.05, (G, A)), 0.5, 0.99)
    th = np.where(rng.random((G, A)) < 0.5, coh, 1 - coh); attr = (rng.random((G * S, A)) < th[gen]).astype(float)
    return rng, gen, attr
def feats(sup_vals):   # sup_vals: (n_support, A)
    m = sup_vals.mean(0); agree = np.maximum(m, 1 - m)
    return np.hstack([np.eye(A), agree[:, None], np.full((A, 1), len(sup_vals) / 4)]), m
def gain(m, n, glob, truth):   # per-attribute log-lik gain of using the support mean vs the global rate
    p = (m * n + glob) / (n + 1); p = np.clip(p, 0.02, 0.98)
    ll = np.where(truth > 0, np.log(p), np.log(1 - p)); l0 = np.where(truth > 0, np.log(glob), np.log(1 - glob)); return ll - l0
def acc(m, n, glob, truth, chosen):
    p = np.where(chosen, (m * n + glob) / (n + 1), glob); return np.mean((p > 0.5) == (truth > 0.5))
def run(seed, epochs=300, lr=0.05):
    rng, gen, attr = world(seed)
    train = {g: [g * S + i for i in range(1, S)] for g in range(GS)}; test = {g: g * S for g in range(GS)}
    glob = attr[[s for g in train for s in train[g]]].mean(0)
    episodes = []
    for g in range(GS):
        for q in train[g]:
            sup = [s for s in train[g] if s != q]; f, m = feats(attr[sup]); episodes.append((f, m, len(sup), attr[q]))
    D = A + 2; th_rl = np.zeros(D); th_sv = np.zeros(D)
    # supervised usefulness: least squares of per-summary gain on features
    Xs = np.vstack([e[0] for e in episodes]); ys = np.concatenate([gain(e[1], e[2], glob, e[3]) for e in episodes])
    th_sv = np.linalg.lstsq(Xs + 1e-9, ys, rcond=None)[0]
    # transfer-reward RL: Plackett-Luce sampling of K items by softmax(scores); reward = total transfer gain; group baseline
    for ep in range(epochs):
        for f, m, n, truth in [episodes[i] for i in rng.permutation(len(episodes))[:32]]:
            sc = f @ th_rl; samples = []; R = []
            for k in range(8):
                avail = np.ones(A, bool); pick = []; grad = np.zeros(D)
                for _ in range(K):
                    z = np.where(avail, sc, -np.inf); p = np.exp(z - z[avail].max()); p /= p.sum()
                    j = rng.choice(A, p=p); grad += f[j] - p @ f; avail[j] = False; pick.append(j)
                samples.append(grad); R.append(gain(m, n, glob, truth)[pick].sum())
            R = np.array(R); adv = R - R.mean()
            th_rl += lr * sum(a_ * g_ for a_, g_ in zip(adv, samples)) / 8
    out = {}
    for name in ["random", "most-confident", "transfer-RL", "supervised usefulness", "oracle"]:
        A_, Gn = [], []
        for g in range(GS):
            f, m = feats(attr[train[g]]); truth = attr[test[g]]; gn = gain(m, 4, glob, truth)
            if name == "random": sc = rng.random(A)
            elif name == "most-confident": sc = f[:, A] + 1e-3 * rng.random(A)
            elif name == "transfer-RL": sc = f @ th_rl
            elif name == "supervised usefulness": sc = f @ th_sv
            else: sc = gn
            ch = np.zeros(A, bool); ch[np.argsort(-sc)[:K]] = True
            A_.append(acc(m, 4, glob, truth, ch)); Gn.append(gn[ch].sum())
        out[name] = (100 * np.mean(A_), np.mean(Gn))
    return out
if __name__ == "__main__":
    res = {}
    for seed in range(10):
        for k, v in run(seed).items(): res.setdefault(k, []).append(v)
    print(f"mock v9 (10 seeds; held-out species; budget {K} of {A} summaries)")
    for k, v in res.items():
        v = np.array(v); print(f"  {k:24s} acc {v[:,0].mean():5.1f} ± {v[:,0].std():3.1f}   log-lik gain {v[:,1].mean():6.3f}")
