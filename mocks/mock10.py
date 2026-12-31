"""Mock v10 (numpy, synthetic): can RL beat iterative trajectory SFT at sequential, adaptive knowledge composition, and
do conservative error correction or counterfactual branching help?
Episode: question type t (6 types); 12 binary knowledge items; the policy recalls up to 4 items one at a time (seeing each
value), then answers through a frozen evaluator = exact empirical posterior P(y | t, observed items) over a bank of 100k
training episodes. Reward = 1[correct] - 0.02 per recall.
  A independent    each item is a noisy copy of y (reliability 0.5-0.85)
  B complementary  y = o_a XOR o_b (5% noise)
  C sequential     switch k -> second switch a or b -> leaf e/f or g/h predicts y (0.92); switches observed with 8% flips;
                   one conflict item copies the leaf of the wrong branch. A fixed set of 4 cannot cover the tree.
Policy: logits(action | t, observed) = th[t] + sum_i ph[t, i, value_i]; actions = 12 items + answer.
Start policy for every post-SFT method: trajectory SFT (imitation of successful random-policy trajectories).
Post-SFT methods, each with the same budget of sampled rollouts (BUDGET), greedy test on 4000 new episodes:
  iterative trajectory SFT | GRPO | failure-driven GRPO | conservative RL (CEPO: competence-adaptive KL to SFT + replay
  of SFT-correct trajectories) | counterfactual branch SFT | counterfactual branching RL | branching RL + adaptive KL.
Static references: transfer-aware SFT (top-4 by individual usefulness), supervised joint selection (best fixed set)."""
import numpy as np, itertools
T, J, B, COST, BUDGET = 6, 12, 4, 0.02, 48000
def make_world(setting, rng):
    if setting == "A":
        r = rng.uniform(0.5, 0.85, (T, J))
        def gen(t):
            y = int(rng.random() < 0.5); return np.where(rng.random(J) < r[t], y, 1 - y).astype(np.int8), y
    elif setting == "B":
        pairs = [tuple(rng.choice(J, 2, replace=False)) for _ in range(T)]
        def gen(t):
            o = (rng.random(J) < 0.5).astype(np.int8); a, b = pairs[t]; y = int(o[a] ^ o[b])
            return o, (1 - y if rng.random() < 0.05 else y)
    else:
        roles = [rng.choice(J, 8, replace=False) for _ in range(T)]
        def gen(t):
            k, a, b, e, f, g, h, cf = roles[t]; o = (rng.random(J) < 0.5).astype(np.int8); y = int(rng.random() < 0.5)
            leaf = (e if o[a] == 0 else f) if o[k] == 0 else (g if o[b] == 0 else h)
            other = (g if o[b] == 0 else h) if o[k] == 0 else (e if o[a] == 0 else f)
            o[leaf] = y if rng.random() < 0.92 else 1 - y; o[cf] = o[other]
            for s in (k, a, b):
                if rng.random() < 0.08: o[s] = 1 - o[s]
            return o, y
    return gen
class Evaluator:
    def __init__(s, gen, rng, n=100000):
        s.t = rng.integers(0, T, n); s.O = np.zeros((n, J), np.int8); s.Y = np.zeros(n, np.int8)
        for i in range(n): s.O[i], s.Y[i] = gen(s.t[i])
        s.byt = {t: (s.O[s.t == t], s.Y[s.t == t]) for t in range(T)}; s.cache = {}
    def p1(s, t, obs):
        key = (t, tuple(sorted(obs.items())))
        if key not in s.cache:
            O, Y = s.byt[t]; m = np.ones(len(Y), bool)
            for i, v in obs.items(): m &= O[:, i] == v
            s.cache[key] = (Y[m].sum() + 1) / (m.sum() + 2)
        return s.cache[key]
def softmax(z): z = z - z.max(); e = np.exp(z); return e / e.sum()
def logits(P, t, obs):
    z = P["th"][t].copy()
    for i, v in obs.items(): z += P["ph"][t, i, v]
    for i in obs: z[i] = -np.inf
    if len(obs) >= B: z[:J] = -np.inf
    return z
def new_policy(): return {"th": np.zeros((T, J + 1)), "ph": np.zeros((T, J, 2, J + 1))}
def copyP(P): return {k: v.copy() for k, v in P.items()}
def rollout(P, t, o, rng, greedy=False, prefix=None):
    obs = dict(prefix or {}); steps = []
    while True:
        z = logits(P, t, obs); p = softmax(z); a = int(np.argmax(z)) if greedy else int(rng.choice(J + 1, p=p))
        steps.append((dict(obs), a))
        if a == J: return obs, steps
        obs[a] = int(o[a])
def R(E, t, obs, y): return float((E.p1(t, obs) > 0.5) == y) - COST * len(obs)
def logp(P, t, obs, a): return np.log(softmax(logits(P, t, obs))[a] + 1e-12)
def add_grad(P, G, t, obs, a, w):
    p = softmax(logits(P, t, obs)); d = -p; d[a] += 1; d = np.nan_to_num(d) * w
    G["th"][t] += d
    for i, v in obs.items(): G["ph"][t, i, v] += d
def imitate(P, pairs, epochs=4, lr=1.0):
    for _ in range(epochs):
        G = {k: np.zeros_like(v) for k, v in P.items()}
        for t, obs, a in pairs: add_grad(P, G, t, obs, a, 1.0)
        n = max(len(pairs), 1)
        for k in P: P[k] += lr * G[k] / n * 30
    return P
def run(setting, seed):
    rng = np.random.default_rng(seed); gen = make_world(setting, rng); E = Evaluator(gen, rng)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]
    def evaluate(P=None, static=None):
        res = []
        for t, o, y in test:
            obs = {i: int(o[i]) for i in static[t]} if static is not None else rollout(P, t, o, rng, greedy=True)[0]
            res.append(((E.p1(t, obs) > 0.5) == y, len(obs)))
        return np.array(res, float)
    out = {}
    tr = [(t, *gen(t)) for t in rng.integers(0, T, 3000)]
    def set_acc(t, S): return np.mean([(E.p1(t, {i: int(o[i]) for i in S}) > 0.5) == y for tt, o, y in tr if tt == t]) - COST * len(S)
    out["transfer-aware SFT (static top-4)"] = evaluate(static={t: np.argsort([-set_acc(t, (j,)) for j in range(J)])[:B] for t in range(T)})
    out["supervised joint selection (static)"] = evaluate(static={t: max((S for m in range(B + 1) for S in itertools.combinations(range(J), m)), key=lambda S: set_acc(t, S)) for t in range(T)})
    P0 = new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = rollout(P0, t, o, rng)
        if R(E, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = imitate(new_policy(), pairs); out["trajectory SFT (start policy)"] = evaluate(Ps)
    bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    sft_ok = np.array([R(E, t, rollout(Ps, t, o, rng, greedy=True)[0], y) > 0.5 for t, o, y in bank])
    # competence c(x): SFT success rate over 4 samples per bank episode (counted in no budget: shared pre-computation)
    comp = np.array([np.mean([R(E, t, rollout(Ps, t, o, rng)[0], y) > 0.5 for _ in range(4)]) for t, o, y in bank])
    replay = []
    for (t, o, y), ok in zip(bank, sft_ok):
        if ok: replay += [(t, s, a) for s, a in rollout(Ps, t, o, rng, greedy=True)[1]]
    def iterative_sft():
        P = copyP(Ps); used = 0
        while used < BUDGET:
            pairs = []
            for _ in range(BUDGET // 5):
                t = rng.integers(T); o, y = gen(t); obs, st = rollout(P, t, o, rng); used += 1
                if R(E, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
            P = imitate(P, pairs)
        return P
    def grpo(failure=False, cepo=False):
        P = copyP(Ps); used = 0; w = np.where(sft_ok, 0.2, 0.8) if (failure or cepo) else np.ones(len(bank)); w = w / w.sum()
        bmin, bmax = 0.01, 0.3
        while used < BUDGET:
            G = {k: np.zeros_like(v) for k, v in P.items()}
            for _ in range(16):
                i = rng.choice(len(bank), p=w); t, o, y = bank[i]; trajs = []; rs = []
                beta = bmin + (bmax - bmin) * comp[i]
                for k in range(8):
                    obs, st = rollout(P, t, o, rng); used += 1; r = R(E, t, obs, y)
                    if cepo: r -= beta * sum(logp(P, t, s, a) - logp(Ps, t, s, a) for s, a in st)
                    trajs.append(st); rs.append(r)
                adv = np.array(rs) - np.mean(rs)
                for a_, st in zip(adv, trajs):
                    for s, a in st: add_grad(P, G, t, s, a, a_ / 128)
            for k in P: P[k] += 3.0 * G[k]
            if cepo and replay:
                sub = [replay[j] for j in rng.choice(len(replay), min(64, len(replay)), replace=False)]; P = imitate(P, sub, epochs=1, lr=0.1)
        return P
    def branching(mode, adaptive=False):
        """Counterfactual branching: take a sampled trajectory on a (failure-weighted) episode; at each decision point,
        try K=4 alternative actions, each continued by one rollout -> Q(s, a); local advantage = Q - mean Q."""
        P = copyP(Ps); used = 0; w = np.where(sft_ok, 0.2, 0.8); w = w / w.sum(); pairs = []
        while used < BUDGET:
            G = {k: np.zeros_like(v) for k, v in P.items()}
            for _ in range(8):
                i = rng.choice(len(bank), p=w); t, o, y = bank[i]; obs, st = rollout(P, t, o, rng); used += 1
                beta = (0.01 + 0.29 * comp[i]) if adaptive else 0.0
                for s, a in st:
                    z = logits(P, t, s); legal = np.where(np.isfinite(z))[0]; alts = rng.choice(legal, min(4, len(legal)), replace=False)
                    Q = []
                    for b in alts:
                        if b == J: Q.append(R(E, t, s, y)); continue
                        pre = dict(s); pre[b] = int(o[b]); ob2, st2 = rollout(P, t, o, rng, prefix=pre); used += 1
                        Q.append(R(E, t, ob2, y) - beta * (logp(P, t, s, b) - logp(Ps, t, s, b)))
                    Q = np.array(Q)
                    if mode == "rl":
                        for b, q in zip(alts, Q - Q.mean()): add_grad(P, G, t, s, int(b), q / 8)
                    elif Q.max() > Q.min(): pairs.append((t, s, int(alts[Q.argmax()])))
            if mode == "rl":
                for k in P: P[k] += 3.0 * G[k]
            elif len(pairs) > 200: P = imitate(P, pairs, epochs=2); pairs = []
        return P
    out["iterative trajectory SFT"] = evaluate(iterative_sft())
    out["GRPO"] = evaluate(grpo())
    out["failure-driven GRPO"] = evaluate(grpo(failure=True))
    out["conservative RL (adaptive KL + replay)"] = evaluate(grpo(cepo=True))
    out["counterfactual branch SFT"] = evaluate(branching("sft"))
    out["counterfactual branching RL"] = evaluate(branching("rl"))
    out["branching RL + adaptive KL"] = evaluate(branching("rl", adaptive=True))
    base = out["trajectory SFT (start policy)"][:, 0]
    return {k: (100 * v[:, 0].mean(), v[:, 1].mean(), 100 * v[base > 0, 0].mean(), 100 * v[base == 0, 0].mean()) for k, v in out.items()}
if __name__ == "__main__":
    import sys
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10; sets = sys.argv[2] if len(sys.argv) > 2 else "ABC"
    for setting in sets:
        res = {}
        for seed in range(seeds):
            for k, v in run(setting, seed).items(): res.setdefault(k, []).append(v)
        print(f"\nV10-{setting}  ({seeds} seeds; 4,000 test episodes; preserved/recovered relative to the start policy)", flush=True)
        print(f"  {'method':40s} {'accuracy':>11s} {'recalls':>8s} {'preserved':>10s} {'recovered':>10s}")
        for k, v in res.items():
            v = np.array(v); m = v.mean(0); s = v.std(0)
            print(f"  {k:40s} {m[0]:6.1f}±{s[0]:3.1f} {m[1]:8.2f} {m[2]:10.1f} {m[3]:10.1f}", flush=True)
