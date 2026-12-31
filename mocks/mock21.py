"""Mock 21 (numpy, synthetic): field-aware KUGPO. Worlds, knowledge loop, budget and policies as mock 20.
Field-aware utility = held-out information gain: for each candidate fact j (given what is already recalled), the count table is
split in two halves; probabilities estimated on one half are scored (log loss, bits) on the other half, with and without splitting
on fact j; the drop in held-out log loss, averaged over both directions, is HIG_j. It measures how much of a fact's usefulness
carries over to items not used to estimate it (the analogue of how inheritable a property is); facts whose apparent gain comes
from small counts get HIG near or below 0. Arms (F = field-aware features in place of plain information gain):
  1 start  4 greedy IG rule  4F greedy HIG rule  5 utility SFT (IG)  5F utility SFT (HIG)  7 plain GRPO (Method E)
  8 KUGPO (IG)  8F field-aware KUGPO (HIG)  9F 8F with HIG shuffled across facts
Success criterion, fixed before running: 8F > 70 in world C, and on the mean over the three worlds 8F beats 4F, 5F, 4 and 5
with paired 95% intervals above 0."""
import numpy as np, mock10 as V, mock11 as M
from mock18 import Pol, stats, ent
T, J, B, CYC, KR, RLU = V.T, V.J, V.B, 6, 4000, 4000
def ll(y, n, p): p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log2(p) + (n - y) * np.log2(1 - p))
def hstats(E, t, obs, cache):
    key = ('h', t, tuple(sorted(obs.items())))
    if key not in cache:
        IG, rel, H, ln = stats(E, t, obs, cache)
        m = E.t == t
        for i, v in obs.items(): m &= E.O[:, i] == v
        idx = np.where(m)[0]; O, Y = E.O[idx], E.Y[idx].astype(float); h = (idx % 2 == 0)
        g = np.zeros(J); nb = 0
        for a, b in ((h, ~h), (~h, h)):
            Oa, Ya, Ob, Yb = O[a], Y[a], O[b], Y[b]; nb += len(Yb)
            if len(Yb) == 0: continue
            base = ll(Yb.sum(), len(Yb), (Ya.sum() + 1) / (len(Ya) + 2))
            for v in (0, 1):
                ma, mb = Oa == v, Ob == v
                pa = ((Ya[:, None] * ma).sum(0) + 1) / (ma.sum(0) + 2)
                g -= ll((Yb[:, None] * mb).sum(0), mb.sum(0), pa)
            g += base
        cache[key] = (g / max(nb, 1), rel, H, ln)
    return cache[key]
class PolF(Pol):
    def feat(s, t, obs):
        IG, rel, H, ln = hstats(s.E, t, obs, s.c1); IGp = hstats(s.Ep, t, obs, s.c0)[0]
        F = np.stack([10 * IG, 10 * (IG - IGp), rel / 3, np.full(J, 3 * H)], 1)
        if s.shuf: F = F[s.rng.permutation(J)]
        return F, np.array([3 * H, ln / 3, 1.0])

def run(seed, world):
    rng = np.random.default_rng(seed); gen = V.make_world(world, rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); res_t, res_O, res_Y = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    Efull = E0.copy(); Efull.add(res_t[:24000], res_O[:24000], res_Y[:24000])
    def score_obs(E, f): return np.array([(E.p1(t, f(t, o)) > 0.5) == y for t, o, y in test])
    def greedy_obs(E, t, o, eps, c, sf):
        obs = {}
        while len(obs) < B:
            U = sf(E, t, obs, c)[0].copy(); U[list(obs)] = -9; j = int(np.argmax(U))
            if U[j] < eps: break
            obs[j] = int(o[j])
        return obs
    EPS = (-0.01, 0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16)
    def tune_eps(E, c, sf): return max((np.mean([V.R(E, t, greedy_obs(E, t, o, e, c, sf), y) for t, o, y in bank]), e) for e in EPS)[1]
    def train(policy="grpo", know=True, shuffle=False, field=False):
        pol = (PolF if field else Pol)(Ps, know=know, general=True, shuffle=shuffle, rng=rng); E = E0.copy(); ptr = 0
        for c in range(CYC):
            Ep = E.copy(); E.add(res_t[ptr:ptr + KR], res_O[ptr:ptr + KR], res_Y[ptr:ptr + KR]); ptr += KR
            pol.set_tables(E, Ep); left = RLU
            while left >= 128:
                G = pol.zero(); sp = []
                for _ in range(16):
                    t, o, y = bank[rng.integers(len(bank))]; tr, rs = [], []
                    for _ in range(8):
                        ob, st = pol.rollout(t, o, rng); left -= 1; tr.append(st); rs.append(V.R(E, t, ob, y))
                    if policy == "sft": sp += [(t, s, a) for st, r in zip(tr, rs) if r > 0.5 for s, a in st]
                    else:
                        adv = np.array(rs) - np.mean(rs)
                        for a_, st in zip(adv, tr):
                            for s, a in st: pol.grad(G, t, s, a, a_ / 128)
                if policy == "sft":
                    for t, s, a in sp: pol.grad(G, t, s, a, 1 / max(len(sp), 1))
                    pol.step(G, 10.0)
                else: pol.step(G, 3.0)
        return pol, E
    res = {"1 start": score_obs(E0, lambda t, o: V.rollout(Ps, t, o, rng, greedy=True)[0])}
    for name, sf in (("4 greedy IG rule", stats), ("4F greedy field-aware rule", hstats)):
        c = {}; e = tune_eps(Efull, c, sf); res[name] = score_obs(Efull, lambda t, o: greedy_obs(Efull, t, o, e, c, sf))
    for name, kw in (("5 utility SFT (IG)", dict(policy="sft")), ("5F utility SFT (field-aware)", dict(policy="sft", field=True)),
                     ("7 plain GRPO (Method E)", dict(know=False)), ("8 KUGPO (IG)", dict()),
                     ("8F field-aware KUGPO", dict(field=True)), ("9F 8F, shuffled utility", dict(field=True, shuffle=True))):
        pol, E = train(**kw); res[name] = score_obs(E, lambda t, o: pol.rollout(t, o, rng, greedy=True)[0])
    return {k: 100 * a.mean() for k, a in res.items()}

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    seeds = int(sys.argv[1]); worlds = sys.argv[2] if len(sys.argv) > 2 else "ABC"
    jobs = [(s, w) for w in worlds for s in range(seeds)]
    with Pool(8) as pl: R = pl.starmap(run, jobs)
    keys = list(R[0]); out = {w: np.array([[r[k] for k in keys] for (s, ww), r in zip(jobs, R) if ww == w]) for w in worlds}
    out["mean"] = np.mean([out[w] for w in worlds], 0)
    main = keys.index("8F field-aware KUGPO")
    def ci(d): h = 2.262 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0; return f"{d.mean():+6.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}] {int((d > 0).sum())}/{len(d)}"
    print(f"mock 21 field-aware KUGPO, {seeds} paired seeds; accuracy (sd); 8F minus arm, paired [95% CI] wins")
    for w in list(worlds) + ["mean"]:
        A = out[w]; print(f" world {w} ({ {'A':'independent','B':'XOR','C':'sequential tree','mean':'mean of worlds'}[w] })")
        for i, k in enumerate(keys): print(f"  {k:32s} {A[:, i].mean():5.1f} ({A[:, i].std():3.1f})   {ci(A[:, main] - A[:, i]) if i != main else ''}")
