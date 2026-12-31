"""Mock 18 (numpy, synthetic): KRPO, knowledge-conditioned residual policy optimisation. World/start/budget = mock 11 (C):
6 cycles x (4,000 untargeted KR examples + 4,000 RL units). Knowledge features from the current count table K
(computing them costs no units here; in a VLM they would):
  per candidate fact j: information gain IG_j = H(Y|t,S) - sum_v P(v) H(Y|t,S,F_j=v) (bits), change of IG_j since the previous
  cycle's table, reliability log(1 + min matches over the two values of j), current answer entropy H; stop: H, log(1+n), bias.
Residual logits: z = z0 (frozen start policy) + f(features) (linear, per type: 4 fact + 3 stop weights = 42 parameters).
  A Method E                        B residual without features (identical to E in theory)
  C KRPO core: knowledge residual   D C with features shuffled across facts (control)
  E information-gain recall, no RL (stop when max IG < eps, eps chosen on training episodes), 24k KR; E' same with 48k KR
  F full trainable policy + the same features       G C + failure sampling (70% current failures, 30% uniform)
  H G + replay of the start model's correct training trajectories (16 per update, counted)   I H with rejection-sampling SFT
Failure flags: start model on the 2,000 training episodes (2,000 units, charged in cycle 1), then updated free from rollouts."""
import numpy as np, mock10 as V, mock11 as M
T, J, B, CYC, KR, RLU = V.T, V.J, V.B, 6, 4000, 4000
def ent(p): p = np.clip(p, 1e-9, 1 - 1e-9); return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
def stats(E, t, obs, cache):
    key = (t, tuple(sorted(obs.items())))
    if key not in cache:
        m = E.t == t
        for i, v in obs.items(): m &= E.O[:, i] == v
        Om, Ym = E.O[m], E.Y[m].astype(bool); n = len(Ym); H = ent((Ym.sum() + 1) / (n + 2))
        n1 = (Om == 1).sum(0); y1 = ((Om == 1) & Ym[:, None]).sum(0); n0 = n - n1; y0 = Ym.sum() - y1; pv1 = (n1 + 1) / (n + 2)
        IG = H - pv1 * ent((y1 + 1) / (n1 + 2)) - (1 - pv1) * ent((y0 + 1) / (n0 + 2))
        cache[key] = (IG, np.log1p(np.minimum(n0, n1)), H, np.log1p(n))
    return cache[key]

class Pol:
    def __init__(s, P0, know=True, general=False, shuffle=False, rng=None):
        s.P0, s.know, s.gen, s.shuf, s.rng = P0, know, general, shuffle, rng
        s.D = V.new_policy(); s.wf = np.zeros((T, 4)); s.ws = np.zeros((T, 3)); s.E = s.Ep = None; s.c1 = {}; s.c0 = {}
    def set_tables(s, E, Ep): s.E, s.Ep, s.c1, s.c0 = E, Ep, {}, {}
    def feat(s, t, obs):
        IG, rel, H, ln = stats(s.E, t, obs, s.c1); IGp = stats(s.Ep, t, obs, s.c0)[0]
        F = np.stack([10 * IG, 10 * (IG - IGp), rel / 3, np.full(J, 3 * H)], 1)
        if s.shuf: F = F[s.rng.permutation(J)]
        return F, np.array([3 * H, ln / 3, 1.0])
    def logits(s, t, obs):
        z = s.P0["th"][t].copy()
        for i, v in obs.items(): z += s.P0["ph"][t, i, v]
        if s.gen:
            z += s.D["th"][t]
            for i, v in obs.items(): z += s.D["ph"][t, i, v]
        F = g = None
        if s.know: F, g = s.feat(t, obs); z[:J] += F @ s.wf[t]; z[J] += g @ s.ws[t]
        for i in obs: z[i] = -np.inf
        if len(obs) >= B: z[:J] = -np.inf
        return z, F, g
    def rollout(s, t, o, rng, greedy=False):
        obs = {}; st = []
        while True:
            z, _, _ = s.logits(t, obs); p = V.softmax(z); a = int(np.argmax(z)) if greedy else int(rng.choice(J + 1, p=p))
            st.append((dict(obs), a))
            if a == J: return obs, st
            obs[a] = int(o[a])
    def zero(s): return {"th": np.zeros_like(s.D["th"]), "ph": np.zeros_like(s.D["ph"]), "wf": np.zeros_like(s.wf), "ws": np.zeros_like(s.ws)}
    def grad(s, G, t, obs, a, w):
        z, F, g = s.logits(t, obs); e = -V.softmax(z); e[a] += 1; e = np.nan_to_num(e) * w
        if s.gen:
            G["th"][t] += e
            for i, v in obs.items(): G["ph"][t, i, v] += e
        if s.know: G["wf"][t] += np.nan_to_num(e[:J] @ F); G["ws"][t] += e[J] * g
    def step(s, G, lr):
        s.D["th"] += lr * G["th"]; s.D["ph"] += lr * G["ph"]; s.wf += lr * G["wf"]; s.ws += lr * G["ws"]

def run(seed):
    rng = np.random.default_rng(seed); gen = V.make_world("C", rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); res_t, res_O, res_Y = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    start = [V.rollout(Ps, t, o, rng, greedy=True) for t, o, y in bank]
    start_ok = np.array([(E0.p1(t, ob) > 0.5) == y for (ob, _), (t, o, y) in zip(start, bank)])
    replay_pool = [[(bank[i][0], s, a) for s, a in start[i][1]] for i in np.where(start_ok)[0]]
    def train(know=True, general=False, shuffle=False, fail=False, replay=False, sft=False):
        pol = Pol(Ps, know, general, shuffle, rng); E = E0.copy(); ptr = 0; flags = ~start_ok
        for c in range(CYC):
            Ep = E.copy(); E.add(res_t[ptr:ptr + KR], res_O[ptr:ptr + KR], res_Y[ptr:ptr + KR]); ptr += KR
            pol.set_tables(E, Ep); left = RLU - (2000 if (fail and c == 0) else 0)
            while left >= 128:
                G = pol.zero(); sp = []
                fl = np.where(flags)[0]
                for _ in range(16):
                    j = rng.choice(fl) if (fail and len(fl) and rng.random() < 0.7) else rng.integers(len(bank))
                    t, o, y = bank[j]; tr, rs = [], []
                    for _ in range(8):
                        ob, st = pol.rollout(t, o, rng); left -= 1; tr.append(st); rs.append(V.R(E, t, ob, y))
                    flags[j] = np.mean([r > 0.5 for r in rs]) < 0.5
                    if sft: sp += [(t, s, a) for st, r in zip(tr, rs) if r > 0.5 for s, a in st]
                    else:
                        adv = np.array(rs) - np.mean(rs)
                        for a_, st in zip(adv, tr):
                            for s, a in st: pol.grad(G, t, s, a, a_ / 128)
                if sft:
                    for t, s, a in sp: pol.grad(G, t, s, a, 1 / max(len(sp), 1))
                    pol.step(G, 30.0)
                else: pol.step(G, 3.0)
                if replay and left >= 16:
                    rp = [p for k in rng.choice(len(replay_pool), 16, replace=False) for p in replay_pool[k]]; Gr = pol.zero()
                    for t, s, a in rp: pol.grad(Gr, t, s, a, 1 / len(rp))
                    pol.step(Gr, 0.6); left -= 16
        return pol, E
    def ig_recall(n_kr):
        E = E0.copy(); E.add(res_t[:n_kr], res_O[:n_kr], res_Y[:n_kr]); cache = {}
        def roll(t, o, eps):
            obs = {}
            while len(obs) < B:
                IG = stats(E, t, obs, cache)[0].copy(); IG[list(obs)] = -1; j = int(np.argmax(IG))
                if IG[j] < eps: break
                obs[j] = int(o[j])
            return obs
        best = max((np.mean([V.R(E, t, roll(t, o, e), y) for t, o, y in bank]), e) for e in (0.0, 0.01, 0.02, 0.04, 0.08, 0.16))[1]
        return np.array([(E.p1(t, roll(t, o, best)) > 0.5) == y for t, o, y in test])
    base = np.array([(E0.p1(t, V.rollout(Ps, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in test])
    res = {"start (trajectory SFT)": base}
    arms = [("A Method E", dict(know=False, general=True)), ("B residual, no features (sanity)", dict(know=False, general=True)),
            ("C KRPO core: knowledge residual", dict()), ("D C, shuffled features", dict(shuffle=True)),
            ("F full policy + features", dict(general=True)), ("G C + failure sampling", dict(fail=True)),
            ("H G + replay", dict(fail=True, replay=True)), ("I H with RS-SFT", dict(fail=True, replay=True, sft=True))]
    for name, kw in arms:
        pol, E = train(**kw); res[name] = np.array([(E.p1(t, pol.rollout(t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in test])
    res["E info-gain recall, no RL, 24k KR"] = ig_recall(24000); res["E' info-gain recall, no RL, 48k KR"] = ig_recall(48000)
    return {k: (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean()) for k, a in res.items()}

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    seeds = int(sys.argv[1])
    with Pool(min(seeds, 8)) as pl: R = pl.map(run, range(seeds))
    keys = list(R[0]); A = np.array([[r[k] for k in keys] for r in R]); ia = keys.index("A Method E")
    print(f"mock 18 KRPO, world C, {seeds} paired seeds, 48,000 units")
    print(f"  {'method':38s} {'accuracy':>10s} {'pres':>6s} {'recov':>6s} {'d vs A, 95% CI (wins)':>26s}")
    for i, k in enumerate(keys):
        m = A[:, i].mean(0); d = A[:, i, 0] - A[:, ia, 0]; h = 2.262 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
        print(f"  {k:38s} {m[0]:5.1f}±{A[:, i, 0].std():3.1f} {m[1]:6.1f} {m[2]:6.1f}   {d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}] ({(d>0).sum()}/{len(d)})")
