"""Mock 15 (numpy, synthetic): Counterfactual knowledge credit on Method E (mock 11 world C, 6 cycles x (4,000 KR + 4,000 RL units)).
Each rollout = 1 unit; each counterfactual answer evaluation or branch rollout = 1 unit (taken from the RL half),
except the 'free' arms (information ceiling, credit not charged).
  A Method E: trajectory advantage R - group mean on every step
  B leave-one-fact-out: recall step j gets C_j = R(tau) - R(tau without fact j) (answer re-scored, no recompute); stop step: trajectory adv.
  C prefix-conditioned: every step k gets R(tau) - R(branch), branch = fresh policy rollout from the state before step k
  D mixed: 0.5 * trajectory adv/sd + 0.5 * LOO local/sd (batch-standardised), stop step trajectory adv
  E Method E + counterfactual SFT: imitate failed trajectories with the harmful fact removed when that makes them right
  F random local credit: B's credits permuted across recall steps in the batch"""
import numpy as np, mock10 as V, mock11 as M
T, J, CYC, KR, RLU = V.T, V.J, 6, 4000, 4000

def run(seed):
    rng = np.random.default_rng(seed); gen = V.make_world("C", rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); res_t, res_O, res_Y = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    def greedy(P, E, eps): return np.array([(E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in eps])

    def train(mode, free=False):
        P, E = V.copyP(Ps), E0.copy(); ptr = 0; extra = 0
        for c in range(CYC):
            E.add(res_t[ptr:ptr + KR], res_O[ptr:ptr + KR], res_Y[ptr:ptr + KR]); ptr += KR; left = RLU
            while left >= 128:
                items = []; sft = []  # (t, s, a, w_traj, local or None)
                for _ in range(16):
                    t, o, y = bank[rng.integers(len(bank))]; tr = []
                    for _ in range(8):
                        obs, st = V.rollout(P, t, o, rng); tr.append((obs, st, V.R(E, t, obs, y))); left -= 1
                    mr = np.mean([r for _, _, r in tr])
                    for obs, st, r in tr:
                        for k, (s, a) in enumerate(st):
                            loc = None
                            if mode in ("B", "D", "E", "F") and a < J:
                                o2 = {i: v for i, v in obs.items() if i != a}; r2 = V.R(E, t, o2, y); loc = r - r2
                                if not free: left -= 1
                                if mode == "E" and r < 0.5 and r2 > 0.5:  # removing fact a fixes the answer
                                    seq = [i for i in obs if i != a]; cur = {}
                                    for i in seq: sft.append((t, dict(cur), i)); cur[i] = int(o[i])
                                    sft.append((t, dict(cur), J))
                            if mode == "C":
                                b, _ = V.rollout(P, t, o, rng, prefix=s); loc = r - V.R(E, t, b, y)
                                if not free: left -= 1
                            items.append((t, s, a, r - mr, loc))
                G = {k: np.zeros_like(v) for k, v in P.items()}
                trj = np.array([it[3] for it in items]); locs = np.array([it[4] for it in items if it[4] is not None])
                if mode == "F" and len(locs): locs = rng.permutation(locs)
                st_t, st_l = trj.std() + 1e-8, (locs.std() + 1e-8 if len(locs) else 1.0); li = 0
                for t, s, a, at, loc in items:
                    if loc is None or mode in ("A", "E"): w = at
                    else:
                        lv = locs[li]; li += 1
                        w = (0.5 * at / st_t + 0.5 * lv / st_l) * st_t if mode == "D" else lv
                    V.add_grad(P, G, t, s, a, w / 128)
                for k in P: P[k] += 3.0 * G[k]
                if sft: P = V.imitate(P, sft, epochs=1, lr=0.01)
            extra += 0
        return P, E
    base = greedy(Ps, E0, test); res = {"start (trajectory SFT)": (100 * base.mean(), 100.0, 0.0)}
    arms = [("A Method E", "A", False), ("B + leave-one-fact-out credit", "B", False), ("C + prefix-conditioned credit", "C", False),
            ("D + mixed trajectory/local credit", "D", False), ("E + counterfactual SFT", "E", False),
            ("F + random local credit (control)", "F", False),
            ("B' LOO credit, free (ceiling)", "B", True), ("C' prefix credit, free (ceiling)", "C", True)]
    for name, m, fr in arms:
        P, E = train(m, fr); a = greedy(P, E, test); res[name] = (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean())
    return res

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    seeds = int(sys.argv[1])
    with Pool(min(seeds, 8)) as pl: R = pl.map(run, range(seeds))
    keys = list(R[0]); A = np.array([[r[k] for k in keys] for r in R]); ia = keys.index("A Method E")
    print(f"mock 15 counterfactual credit, world C, {seeds} paired seeds, 48,000 units (counterfactuals counted except ')")
    print(f"  {'method':38s} {'accuracy':>10s} {'pres':>6s} {'recov':>6s} {'d vs A, 95% CI (wins)':>26s}")
    for i, k in enumerate(keys):
        m = A[:, i].mean(0); d = A[:, i, 0] - A[:, ia, 0]; h = 2.262 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
        print(f"  {k:38s} {m[0]:5.1f}±{A[:, i, 0].std():3.1f} {m[1]:6.1f} {m[2]:6.1f}   {d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}] ({(d>0).sum()}/{len(d)})")
