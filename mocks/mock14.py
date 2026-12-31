"""Mock 14 (numpy, synthetic): Temporal Error-Guided Policy Optimisation (TEPO) on top of mock-11 Method E.
Method E: 6 cycles x (4,000 untargeted KR examples, then 4,000 GRPO rollouts; 16 eps x 8 rollouts per update).
Every observation/preservation unit is taken from the same cycle's 4,000 RL units:
  start-model correctness on the bank (2,000, cycle 1) and on 128 fixed dev episodes; per window of W updates:
  greedy re-check of a fixed 128-example bank watch set + the 128 dev episodes; 1 unit per replayed trajectory.
Training histories E(x) (bank) drive sampling/replay; dev histories drive the controller only.
  A Method E                          B + instantaneous error sampling (mu=0)    C + smoothed error sampling (mu=0.8)
  D + persistent-forgetting replay    E(TEPO) smoothed sampling + adaptive preservation (controller on U=.35R-.65F)
  F Method E + untargeted replay of the same volume as TEPO(W=8)                G TEPO with rejection-sampling SFT"""
import numpy as np, mock10 as V, mock11 as M
T, CYC, KR, RLU, GAM, LAMMAX = V.T, 6, 4000, 4000, 0.3, 4.0

def run(seed):
    rng = np.random.default_rng(seed); gen = V.make_world("C", rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); res_t, res_O, res_Y = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; dev = [(t, *gen(t)) for t in rng.integers(0, T, 128)]
    bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    def greedy(P, E, eps): return np.array([(E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in eps])
    start_traj = [V.rollout(Ps, t, o, rng, greedy=True)[1] for t, o, y in bank]
    orig_b = greedy(Ps, E0, bank); orig_d = greedy(Ps, E0, dev); watch = rng.choice(len(bank), 128, replace=False)

    def train(sample=None, mu=0.8, pres=None, W=8, sft=False, fixed_vol=0):
        """sample: None|'err'; pres: None|'fixed'|'adaptive'|'untargeted'"""
        P, E = V.copyP(Ps), E0.copy(); ptr = 0; Hx = np.zeros(len(bank)); rot = 0
        p, Rs, Fs, Uprev, Fprev = 0, 0.0, 0.0, -9.0, 9.0; vol = 0; nwin = 0; obs_cost = 0
        monitor = sample is not None or pres in ("fixed", "adaptive")
        for c in range(CYC):
            E.add(res_t[ptr:ptr + KR], res_O[ptr:ptr + KR], res_Y[ptr:ptr + KR]); ptr += KR
            left = RLU - (2000 + 128 if (c == 0 and monitor) else 0); upd = 0
            while left >= 128:
                lam = LAMMAX * min(1.0, (c * RLU + RLU - left) / (0.5 * CYC * RLU))
                w = np.full(len(bank), 1 / len(bank))
                if sample: a_ = 1 + lam * Hx; w = (1 - GAM) * w + GAM * a_ / a_.sum()
                G = {k: np.zeros_like(v) for k, v in P.items()}; sp = []
                for _ in range(16):
                    j = rng.choice(len(bank), p=w); t, o, y = bank[j]; tr, rs = [], []
                    for _ in range(8):
                        ob, st = V.rollout(P, t, o, rng); tr.append(st); rs.append(V.R(E, t, ob, y))
                    if sample:  # free observation from the rollouts themselves
                        e = 1 - np.mean([r > 0.5 for r in rs]); Hx[j] = mu * Hx[j] + (1 - mu) * e
                    if sft: sp += [(t, s, a) for st, r in zip(tr, rs) if r > 0.5 for s, a in st]
                    else:
                        adv = np.array(rs) - np.mean(rs)
                        for a_v, st in zip(adv, tr):
                            for s, a in st: V.add_grad(P, G, t, s, a, a_v / 128)
                left -= 128; upd += 1
                if sft:
                    if sp: P = V.imitate(P, sp, epochs=1)
                else:
                    for k in P: P[k] += 3.0 * G[k]
                if upd % W == 0 and (monitor or pres == "untargeted"):
                    nwin += 1
                    if pres == "untargeted":  # matched-volume replay of random originally-correct trajectories
                        n = min(fixed_vol, left); ids = rng.choice(np.where(orig_b)[0], n, replace=False) if n else []
                        if n: P = V.imitate(P, [(bank[i][0], s, a) for i in ids for s, a in start_traj[i]], epochs=1, lr=0.02); left -= n; vol += n
                        continue
                    sl = watch
                    e = 1 - greedy(P, E, [bank[i] for i in sl]); Hx[sl] = mu * Hx[sl] + (1 - mu) * e; left -= len(sl)
                    cd = greedy(P, E, dev); left -= 128
                    R_ = cd[~orig_d].mean(); F_ = 1 - cd[orig_d].mean(); Rs = .5 * Rs + .5 * R_; Fs = .5 * Fs + .5 * F_
                    U = .35 * Rs - .65 * Fs
                    if pres == "adaptive":
                        if Fs > Fprev and U <= Uprev: p = min(p + 1, 4)
                        elif U > Uprev: p = max(p - 1, 0)
                    elif pres == "fixed": p = 2
                    Uprev, Fprev = U, Fs
                    if pres and p > 0:
                        forg = np.where(orig_b & (Hx > 0.5))[0]
                        if len(forg):
                            ids = rng.choice(forg, min(len(forg), 32 * p, max(left, 0)), replace=False)
                            if len(ids):
                                P = V.imitate(P, [(bank[i][0], s, a) for i in ids for s, a in start_traj[i]], epochs=1, lr=0.02)
                                left -= len(ids); vol += len(ids)
        return P, E, vol, nwin
    out = {}; base = greedy(Ps, E0, test)
    out["A Method E (v11)"] = train()
    out["B + instantaneous error sampling"] = train("err", mu=0.0)
    out["C + smoothed error sampling"] = train("err")
    out["D + persistent-forgetting replay"] = train(pres="fixed")
    for W in (4, 8, 16): out[f"E TEPO, window {W}"] = train("err", pres="adaptive", W=W)
    v8 = out["E TEPO, window 8"]; per = int(round(v8[2] / max(v8[3], 1)))
    out["F Method E + matched untargeted replay"] = train(pres="untargeted", fixed_vol=per)
    out["G TEPO (W=8) with RS-SFT"] = train("err", pres="adaptive", sft=True)
    res = {"start (trajectory SFT)": (100 * base.mean(), 100.0, 0.0, 0)}
    for k, (P, E, vol, _) in out.items():
        a = greedy(P, E, test); res[k] = (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean(), vol)
    return res

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    seeds = int(sys.argv[1])
    with Pool(min(seeds, 8)) as pl: R = pl.map(run, range(seeds))
    keys = list(R[0]); A = np.array([[r[k] for k in keys] for r in R]); ia = keys.index("A Method E (v11)")
    print(f"mock 14 TEPO, world C, {seeds} paired seeds, 48,000 units (observation + replay counted)")
    print(f"  {'method':40s} {'accuracy':>10s} {'pres':>6s} {'recov':>6s} {'regr':>6s} {'replay':>6s} {'d vs A (paired)':>16s}")
    for i, k in enumerate(keys):
        m = A[:, i].mean(0); d = A[:, i, 0] - A[:, ia, 0]
        print(f"  {k:40s} {m[0]:5.1f}±{A[:, i, 0].std():3.1f} {m[1]:6.1f} {m[2]:6.1f} {100-m[1]:6.1f} {m[3]:6.0f}"
              f"  {d.mean():+5.2f}±{d.std()/np.sqrt(len(d)):.2f} ({(d>0).sum()}/{len(d)})")
