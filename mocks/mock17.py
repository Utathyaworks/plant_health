"""Mock 17 (numpy, synthetic): residual policies on Method E (mock 11 world C, 6 x (4,000 KR + 4,000 GRPO rollouts)).
Logits z = z0 (frozen start policy) + a * dz. dz = dth[t] + sum dph[t,i,v] (general residual)
  + w_t * g_i for recall actions + u_t * c for stop (knowledge terms, read from the CURRENT count table K):
  g_i = expected |p - 0.5| after recalling fact i (over its value distribution in K) - current |p - 0.5|;  c = current |p - 0.5|.
  A Method E                      B residual, a=1 (identical to E in theory: sanity check)
  C residual, a=0.5 (= E at 1/4 learning rate)       D residual + decay toward 0 (pull to the start policy)
  E gated residual: a_t = sigmoid(gamma_t), learned per type    F knowledge-conditioned residual (general + knowledge terms)
  G knowledge terms only (2 parameters per type)       H F with knowledge features shuffled across facts (control)"""
import numpy as np, mock10 as V, mock11 as M
T, J, B, CYC, KR, RLU = V.T, V.J, V.B, 6, 4000, 4000

def feats(E, t, obs, cache):
    key = (t, tuple(sorted(obs.items())))
    if key in cache: return cache[key]
    m = E.t == t
    for i, v in obs.items(): m &= E.O[:, i] == v
    Om, Ym = E.O[m], E.Y[m].astype(bool); n = len(Ym); pc = (Ym.sum() + 1) / (n + 2); c = abs(pc - 0.5)
    n1 = (Om == 1).sum(0); y1 = ((Om == 1) & Ym[:, None]).sum(0); n0 = n - n1; y0 = Ym.sum() - y1
    pv1 = (n1 + 1) / (n + 2); g = pv1 * abs((y1 + 1) / (n1 + 2) - .5) + (1 - pv1) * abs((y0 + 1) / (n0 + 2) - .5) - c
    cache[key] = (10 * g, 10 * c); return cache[key]

class Pol:
    def __init__(s, P0, a=1.0, general=True, know=False, gate=False, decay=0.0, shuffle=False, rng=None):
        s.P0, s.a, s.gen, s.know, s.gate, s.decay, s.shuf, s.rng = P0, a, general, know, gate, decay, shuffle, rng
        s.D = V.new_policy(); s.w = np.zeros(T); s.u = np.zeros(T); s.gam = np.zeros(T); s.cache = {}
    def alpha(s, t): return 1 / (1 + np.exp(-s.gam[t])) if s.gate else s.a
    def dz(s, t, obs, E):
        d = np.zeros(J + 1); g = None
        if s.gen:
            d += s.D["th"][t]
            for i, v in obs.items(): d += s.D["ph"][t, i, v]
        if s.know:
            g, c = feats(E, t, obs, s.cache)
            if s.shuf: g = s.rng.permutation(g)
            d[:J] += s.w[t] * g; d[J] += s.u[t] * c
        return d, g
    def probs(s, t, obs, E):
        d, g = s.dz(t, obs, E); z = s.P0["th"][t].copy()
        for i, v in obs.items(): z += s.P0["ph"][t, i, v]
        z = z + s.alpha(t) * d
        for i in obs: z[i] = -np.inf
        if len(obs) >= B: z[:J] = -np.inf
        return V.softmax(z), z, d, g
    def rollout(s, t, o, E, rng, greedy=False):
        obs = {}; st = []
        while True:
            p, z, _, _ = s.probs(t, obs, E); a = int(np.argmax(z)) if greedy else int(rng.choice(J + 1, p=p))
            st.append((dict(obs), a))
            if a == J: return obs, st
            obs[a] = int(o[a])
    def grad(s, Gs, t, obs, a, w, E):
        p, _, d, g = s.probs(t, obs, E); e = -p; e[a] += 1; e = np.nan_to_num(e); al = s.alpha(t)
        if s.gen:
            Gs["th"][t] += al * w * e
            for i, v in obs.items(): Gs["ph"][t, i, v] += al * w * e
        if s.know:
            Gs["w"][t] += al * w * (e[:J] * g).sum(); Gs["u"][t] += al * w * e[J] * feats(E, t, obs, s.cache)[1]
        if s.gate: Gs["gam"][t] += w * al * (1 - al) * (e * np.nan_to_num(d)).sum()

def run(seed):
    rng = np.random.default_rng(seed); gen = V.make_world("C", rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); res_t, res_O, res_Y = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    def train(**kw):
        pol = Pol(Ps, rng=rng, **kw); E = E0.copy(); ptr = 0
        for c in range(CYC):
            E.add(res_t[ptr:ptr + KR], res_O[ptr:ptr + KR], res_Y[ptr:ptr + KR]); ptr += KR; pol.cache = {}; left = RLU
            while left >= 128:
                Gs = {"th": np.zeros_like(pol.D["th"]), "ph": np.zeros_like(pol.D["ph"]), "w": np.zeros(T), "u": np.zeros(T), "gam": np.zeros(T)}
                for _ in range(16):
                    t, o, y = bank[rng.integers(len(bank))]; tr, rs = [], []
                    for _ in range(8):
                        ob, st = pol.rollout(t, o, E, rng); left -= 1; tr.append(st); rs.append(V.R(E, t, ob, y))
                    adv = np.array(rs) - np.mean(rs)
                    for a_, st in zip(adv, tr):
                        for s, a in st: pol.grad(Gs, t, s, a, a_ / 128, E)
                pol.D["th"] += 3.0 * Gs["th"]; pol.D["ph"] += 3.0 * Gs["ph"]
                pol.w += 3.0 * Gs["w"]; pol.u += 3.0 * Gs["u"]; pol.gam += 3.0 * Gs["gam"]
                if pol.decay: pol.D["th"] *= 1 - pol.decay; pol.D["ph"] *= 1 - pol.decay
        return pol, E
    def acc(pol, E):
        if pol is None: return np.array([(E0.p1(t, V.rollout(Ps, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in test])
        return np.array([(E.p1(t, pol.rollout(t, o, E, rng, greedy=True)[0]) > 0.5) == y for t, o, y in test])
    base = acc(None, None); res = {"start (trajectory SFT)": (100 * base.mean(), 100.0, 0.0, 0.0)}
    # Method E = ordinary policy updates: implemented as residual a=1 on the same code path is the sanity arm, so run E via mock-11 code
    P, E = V.copyP(Ps), E0.copy(); ptr = 0
    for c in range(CYC):
        E.add(res_t[ptr:ptr + KR], res_O[ptr:ptr + KR], res_Y[ptr:ptr + KR]); ptr += KR; left = RLU
        while left >= 128:
            G = {k: np.zeros_like(v) for k, v in P.items()}
            for _ in range(16):
                t, o, y = bank[rng.integers(len(bank))]; tr, rs = [], []
                for _ in range(8):
                    ob, st = V.rollout(P, t, o, rng); left -= 1; tr.append(st); rs.append(V.R(E, t, ob, y))
                adv = np.array(rs) - np.mean(rs)
                for a_, st in zip(adv, tr):
                    for s, a in st: V.add_grad(P, G, t, s, a, a_ / 128)
            for k in P: P[k] += 3.0 * G[k]
    a = np.array([(E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in test])
    res["A Method E"] = (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean(), 1.0)
    arms = [("B residual, a=1 (sanity)", {}), ("C residual, a=0.5", {"a": 0.5}), ("D residual + decay to start", {"decay": 0.01}),
            ("E gated residual (learned a)", {"gate": True}), ("F knowledge-conditioned residual", {"know": True}),
            ("G knowledge terms only", {"general": False, "know": True}), ("H F, shuffled features (control)", {"know": True, "shuffle": True})]
    for name, kw in arms:
        pol, E = train(**kw); a = acc(pol, E)
        res[name] = (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean(), float(np.mean([pol.alpha(t) for t in range(T)])))
    return res

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    seeds = int(sys.argv[1])
    with Pool(min(seeds, 8)) as pl: R = pl.map(run, range(seeds))
    keys = list(R[0]); A = np.array([[r[k] for k in keys] for r in R]); ia = keys.index("A Method E")
    print(f"mock 17 residual policies, world C, {seeds} paired seeds, 48,000 units")
    print(f"  {'method':36s} {'accuracy':>10s} {'pres':>6s} {'recov':>6s} {'alpha':>6s} {'d vs A, 95% CI (wins)':>26s}")
    for i, k in enumerate(keys):
        m = A[:, i].mean(0); d = A[:, i, 0] - A[:, ia, 0]; h = 2.262 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
        print(f"  {k:36s} {m[0]:5.1f}±{A[:, i, 0].std():3.1f} {m[1]:6.1f} {m[2]:6.1f} {m[3]:6.2f}   {d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}] ({(d>0).sum()}/{len(d)})")
