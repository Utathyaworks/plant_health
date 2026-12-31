"""Mock 16 (numpy, synthetic): KRAPO, transition-aware consolidation after unrestricted RL. World/start/budget = mock 11 (C).
Cycle: 4,000 untargeted KR examples, then an RL half of 4,000 units that pays for everything:
  transition analysis = greedy check of S=500 training (bank) examples before and after RL (1,000 units);
  consolidation = 1 unit per imitated trajectory (64 per set, balanced, alpha 0.5), SFT 2 epochs, lr 0.3.
  A Method E   B Method F of mock 11 (targeted KR + failure-weighted GRPO + replay of correct trajectories)
  C E + repair forgotten (pre-RL model's correct trajectories on Correct->Wrong examples)
  D E + consolidate recovered (post-RL model's correct trajectories on Wrong->Correct examples)
  E KRAPO: C + D balanced     F KRAPO with rejection-sampling SFT instead of GRPO"""
import numpy as np, mock10 as V, mock11 as M
T, J, CYC, KR, RLU, S, NC = V.T, V.J, 6, 4000, 4000, 500, 64

def run(seed, lr_con=0.3):
    rng = np.random.default_rng(seed); gen = V.make_world("C", rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); res_t, res_O, res_Y = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    def greedy(P, E, eps): return np.array([(E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in eps])
    def gtraj(P, E, i):
        t, o, y = bank[i]; obs, st = V.rollout(P, t, o, rng, greedy=True); return (E.p1(t, obs) > 0.5) == y, [(t, s, a) for s, a in st]
    def policy_step(P, E, n, sft=False, w=None, replay=None):
        used = 0; w = None if w is None else w / w.sum()
        while n - used >= 128:
            G = {k: np.zeros_like(v) for k, v in P.items()}; sp = []
            for _ in range(16):
                t, o, y = bank[rng.choice(len(bank), p=w)]; tr, rs = [], []
                for _ in range(8):
                    ob, st = V.rollout(P, t, o, rng); used += 1; tr.append(st); rs.append(V.R(E, t, ob, y))
                if sft: sp += [(t, s, a) for st, r in zip(tr, rs) if r > 0.5 for s, a in st]
                else:
                    adv = np.array(rs) - np.mean(rs)
                    for a_, st in zip(adv, tr):
                        for s, a in st: V.add_grad(P, G, t, s, a, a_ / 128)
            if sft:
                if sp: P = V.imitate(P, sp, epochs=1)
            else:
                for k in P: P[k] += 3.0 * G[k]
            if replay: P = V.imitate(P, [replay[j] for j in rng.choice(len(replay), min(64, len(replay)), replace=False)], epochs=1, lr=0.02)
        return P
    def krapo(repair, consol, sft=False):
        P, E = V.copyP(Ps), E0.copy(); ptr = 0; nF = nR = 0
        for c in range(CYC):
            E.add(res_t[ptr:ptr + KR], res_O[ptr:ptr + KR], res_Y[ptr:ptr + KR]); ptr += KR
            if not (repair or consol): P = policy_step(P, E, RLU, sft); continue
            idx = rng.choice(len(bank), S, replace=False); pre = [gtraj(P, E, i) for i in idx]
            P1 = policy_step(V.copyP(P), E, RLU - 2 * S - 2 * NC, sft); post = [gtraj(P1, E, i) for i in idx]
            Fs = [pre[k][1] for k in range(S) if pre[k][0] and not post[k][0]]
            Rs = [post[k][1] for k in range(S) if post[k][0] and not pre[k][0]]
            nF += len(Fs); nR += len(Rs); data = []
            if repair and Fs: data += [Fs[j] for j in rng.choice(len(Fs), NC)]
            if consol and Rs: data += [Rs[j] for j in rng.choice(len(Rs), NC)]
            P = V.imitate(P1, [p for tr in data for p in tr], epochs=2, lr=lr_con) if data else P1
        return P, E, nF / CYC, nR / CYC
    out = {}
    out["A Method E"] = krapo(False, False)
    # B Method F (mock 11)
    P, E = V.copyP(Ps), E0.copy(); ptr = 0
    for c in range(CYC):
        fails = []
        for t, o, y in bank:
            obs, _ = V.rollout(P, t, o, rng, greedy=True)
            if (E.p1(t, obs) > 0.5) != y: fails.append((t, obs))
        free = np.arange(ptr, len(res_t)); sel = []
        for t, obs in fails:
            m = res_t[free] == t
            for i, v in obs.items(): m &= res_O[free, i] == v
            sel += list(free[m][:max(1, KR // len(fails))])
        sel = np.array(sorted(set(sel)))[:KR]
        if len(sel) < KR: sel = np.concatenate([sel, np.setdiff1d(free, sel)[:KR - len(sel)]])
        E.add(res_t[sel], res_O[sel], res_Y[sel]); ptr = 0; res_used = np.zeros(len(res_t), bool); res_used[sel] = True
        res_t_, res_O_, res_Y_ = res_t[~res_used], res_O[~res_used], res_Y[~res_used]; res_t, res_O, res_Y = res_t_, res_O_, res_Y_
        w = np.array([0.8 if (E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) != y else 0.2 for t, o, y in bank])
        rep = []
        for i in range(len(bank)):
            ok, tr = gtraj(P, E, i)
            if ok: rep += tr
        P = policy_step(P, E, RLU, w=w, replay=rep)
    out["B Method F (v11)"] = (P, E, 0, 0)
    out["C E + repair forgotten"] = krapo(True, False)
    out["D E + consolidate recovered"] = krapo(False, True)
    out["E KRAPO (repair + consolidate)"] = krapo(True, True)
    out["F KRAPO with RS-SFT"] = krapo(True, True, sft=True)
    base = greedy(Ps, E0, test); res = {"start (trajectory SFT)": (100 * base.mean(), 100.0, 0.0, 0, 0)}
    for k, (P, E, f, r) in out.items():
        a = greedy(P, E, test); res[k] = (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean(), f, r)
    return res

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    seeds = int(sys.argv[1]); lr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
    with Pool(min(seeds, 8)) as pl: R = pl.starmap(run, [(s, lr) for s in range(seeds)])
    keys = list(R[0]); A = np.array([[r[k] for k in keys] for r in R]); ia = keys.index("A Method E")
    print(f"mock 16 KRAPO, world C, {seeds} paired seeds, 48,000 units (transition checks + consolidation counted), lr_con {lr}")
    print(f"  {'method':34s} {'accuracy':>10s} {'pres':>6s} {'recov':>6s} {'F/cyc':>6s} {'R/cyc':>6s} {'d vs A, 95% CI (wins)':>26s}")
    for i, k in enumerate(keys):
        m = A[:, i].mean(0); d = A[:, i, 0] - A[:, ia, 0]; h = 2.262 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
        print(f"  {k:34s} {m[0]:5.1f}±{A[:, i, 0].std():3.1f} {m[1]:6.1f} {m[2]:6.1f} {m[3]:6.0f} {m[4]:6.0f}   {d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}] ({(d>0).sum()}/{len(d)})")
