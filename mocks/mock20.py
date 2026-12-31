"""Mock 20 (numpy, synthetic): KUGPO, knowledge-utility-guided policy optimisation, in three worlds (mock 10):
  A independent (each fact a noisy copy of y), B complementary (y = XOR of two facts: every single fact has zero utility),
  C sequential tree with a conflicting fact (mock 11 world).
Knowledge = count table (3,000 start + 24,000 reconstruction in 6 blocks). Utility features from the current table (mock 18):
conditional information gain of each fact given what is already recalled, its change since the last block, reliability, entropy.
Learning arms use the Method E loop: 6 x (4,000 KR + 4,000 policy units). Units: 1 per rollout / teacher trajectory.
Step sizes: GRPO 3.0 (R - mean), 1.0 for (R - mean)/sd (3.0 collapsed in a check run); SFT 10 (30 fell below start).
  1 SFT start policy, 3k knowledge          2 SFT + reconstruction (start policy, 27k knowledge)
  3 plain RAG: fixed top-4 facts per type by unconditional utility (27k)
  4 greedy utility selection: recall the highest-utility fact until utility < eps (eps chosen on training episodes)
  5 utility-conditioned SFT: feature policy, iterative rejection-sampling SFT on its own successes
  6 utility-guided trajectory SFT: feature policy imitates the greedy rule's correct trajectories
  7 standard GRPO (Method E, no utility)     8 KUGPO: feature policy + GRPO (R - mean)   8b KUGPO, (R - mean)/sd
  9 KUGPO, utility shuffled across facts"""
import numpy as np, mock10 as V, mock11 as M
from mock18 import Pol, stats
T, J, B, CYC, KR, RLU = V.T, V.J, V.B, 6, 4000, 4000

def run(seed, world):
    rng = np.random.default_rng(seed); gen = V.make_world(world, rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); res_t, res_O, res_Y = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    Efull = E0.copy(); Efull.add(res_t[:24000], res_O[:24000], res_Y[:24000]); cache = {}
    def score_obs(E, f): return np.array([(E.p1(t, f(t, o)) > 0.5) == y for t, o, y in test])
    def greedy_obs(E, t, o, eps, c):
        obs = {}; st = []
        while len(obs) < B:
            IG = stats(E, t, obs, c)[0].copy(); IG[list(obs)] = -1; j = int(np.argmax(IG))
            if IG[j] < eps: break
            st.append((dict(obs), j)); obs[j] = int(o[j])
        st.append((dict(obs), J)); return obs, st
    EPS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16)
    def tune_eps(E, c): return max((np.mean([V.R(E, t, greedy_obs(E, t, o, e, c)[0], y) for t, o, y in bank]), e) for e in EPS)[1]
    def train(policy="grpo", know=True, shuffle=False, norm=False):
        pol = Pol(Ps, know=know, general=True, shuffle=shuffle, rng=rng); E = E0.copy(); ptr = 0
        for c in range(CYC):
            Ep = E.copy(); E.add(res_t[ptr:ptr + KR], res_O[ptr:ptr + KR], res_Y[ptr:ptr + KR]); ptr += KR
            pol.set_tables(E, Ep); left = RLU
            if policy == "distil":
                cc = {}; eps = tune_eps(E, cc); left -= len(bank) // 4  # tuning on a quarter-cost proxy
                while left >= 128:
                    G = pol.zero(); sp = []
                    for _ in range(128):
                        t, o, y = bank[rng.integers(len(bank))]; ob, st = greedy_obs(E, t, o, eps, cc); left -= 1
                        if V.R(E, t, ob, y) > 0.5: sp += [(t, s, a) for s, a in st]
                    for t, s, a in sp: pol.grad(G, t, s, a, 1 / max(len(sp), 1))
                    pol.step(G, 30.0)
                continue
            while left >= 128:
                G = pol.zero(); sp = []
                for _ in range(16):
                    t, o, y = bank[rng.integers(len(bank))]; tr, rs = [], []
                    for _ in range(8):
                        ob, st = pol.rollout(t, o, rng); left -= 1; tr.append(st); rs.append(V.R(E, t, ob, y))
                    if policy == "sft": sp += [(t, s, a) for st, r in zip(tr, rs) if r > 0.5 for s, a in st]
                    else:
                        adv = np.array(rs) - np.mean(rs)
                        if norm: adv = adv / (np.std(rs) + 1e-6)
                        for a_, st in zip(adv, tr):
                            for s, a in st: pol.grad(G, t, s, a, a_ / 128)
                if policy == "sft":
                    for t, s, a in sp: pol.grad(G, t, s, a, 1 / max(len(sp), 1))
                    pol.step(G, 10.0)
                else: pol.step(G, 1.0 if norm else 3.0)
        return pol, E
    base = score_obs(E0, lambda t, o: V.rollout(Ps, t, o, rng, greedy=True)[0])
    res = {"1 SFT (start, 3k knowledge)": base}
    res["2 SFT + reconstruction"] = score_obs(Efull, lambda t, o: V.rollout(Ps, t, o, rng, greedy=True)[0])
    top = {t: list(np.argsort(-stats(Efull, t, {}, cache)[0])[:B]) for t in range(T)}
    res["3 plain RAG (fixed top-4)"] = score_obs(Efull, lambda t, o: {i: int(o[i]) for i in top[t]})
    eps = tune_eps(Efull, cache); res["4 greedy utility selection"] = score_obs(Efull, lambda t, o: greedy_obs(Efull, t, o, eps, cache)[0])
    for name, kw in (("5 utility-conditioned SFT (own successes)", dict(policy="sft")), ("6 utility-guided trajectory SFT (greedy teacher)", dict(policy="distil")),
                     ("7 standard GRPO (Method E)", dict(know=False)), ("8 KUGPO (R - mean)", dict()), ("8b KUGPO ((R - mean)/sd)", dict(norm=True)),
                     ("9 KUGPO, shuffled utility", dict(shuffle=True))):
        pol, E = train(**kw); res[name] = score_obs(E, lambda t, o: pol.rollout(t, o, rng, greedy=True)[0])
    return {k: 100 * a.mean() for k, a in res.items()}

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    seeds = int(sys.argv[1]); worlds = sys.argv[2] if len(sys.argv) > 2 else "ABC"
    jobs = [(s, w) for w in worlds for s in range(seeds)]
    with Pool(8) as pl: R = pl.starmap(run, jobs)
    keys = list(R[0]); out = {w: np.array([[r[k] for k in keys] for (s, ww), r in zip(jobs, R) if ww == w]) for w in worlds}
    ik = keys.index("4 greedy utility selection"); ig = keys.index("7 standard GRPO (Method E)")
    print(f"mock 20 KUGPO, {seeds} paired seeds per world, accuracy (sd); paired d vs greedy utility [95% CI]")
    for w in worlds:
        A = out[w]; print(f" world {w} ({ {'A':'independent','B':'complementary (XOR)','C':'sequential tree'}[w] })")
        for i, k in enumerate(keys):
            d = A[:, i] - A[:, ik]; h = 2.262 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
            print(f"  {k:48s} {A[:, i].mean():5.1f} ({A[:, i].std():3.1f})   {d.mean():+6.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}]")
