"""Mock 11 (numpy, synthetic): progressive knowledge + policy optimisation (PKPO) vs matched alternatives.
World: V10 settings (default C, sequential). Unlike v10, KNOWLEDGE is learnable: the answer step is an empirical posterior
fitted to the data the model has been trained on. Start: 3,000 benchmark episodes (knowledge) + trajectory-SFT recall policy.
Reconstruction reservoir: 100,000 further training episodes. Compute: 1 unit per rollout or per reconstruction example;
every method gets BUDGET units after the start. Check set for gating: 2,000 separate training episodes (never test).
  A full reconstruction SFT          all budget as reservoir examples (untargeted)
  B reconstruction SFT -> GRPO       half reservoir, half GRPO rollouts
  C iterative error-driven SFT       cycles: targeted reservoir examples for current failures + rejection-sampling SFT
  D iterative error-driven RL        cycles: GRPO on current failures (knowledge fixed)
  E alternating reconstruction / RL  cycles: untargeted reservoir chunk, then GRPO
  F adaptive                         cycles: targeted reconstruction + failure-driven GRPO + replay of correct trajectories
  G PKPO                             F + dual references (pull to original and to last accepted policy) + accept/reject
                                     gating on the check set (reject a cycle that lowers check accuracy)"""
import numpy as np, mock10 as V
T, J, BUD = V.T, V.J, 48000
class LearnEval:
    def __init__(s, t, O, Y): s.t, s.O, s.Y = t, O, Y; s.cache = {}
    def add(s, t, O, Y): s.t = np.concatenate([s.t, t]); s.O = np.vstack([s.O, O]); s.Y = np.concatenate([s.Y, Y]); s.cache = {}
    def p1(s, t, obs):
        key = (t, tuple(sorted(obs.items())))
        if key not in s.cache:
            m = s.t == t
            for i, v in obs.items(): m &= s.O[:, i] == v
            s.cache[key] = (s.Y[m].sum() + 1) / (m.sum() + 2)
        return s.cache[key]
    def copy(s): return LearnEval(s.t.copy(), s.O.copy(), s.Y.copy())
def draw(gen, rng, n):
    t = rng.integers(0, T, n); O = np.zeros((n, J), np.int8); Y = np.zeros(n, np.int8)
    for i in range(n): O[i], Y[i] = gen(t[i])
    return t, O, Y
def run(seed, setting="C"):
    rng = np.random.default_rng(seed); gen = V.make_world(setting, rng)
    E0 = LearnEval(*draw(gen, rng, 3000)); res_t, res_O, res_Y = draw(gen, rng, 100000); res_used = np.zeros(100000, bool)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; check = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    def acc(P, E, eps): return np.array([(E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in eps])
    def recon(E, n, targets=None):
        """add n reservoir examples; targeted: those matching (type, observed values) of current failure paths"""
        free = np.where(~res_used)[0]
        if targets:
            sel = []
            for t, obs in targets:
                m = res_t[free] == t
                for i, v in obs.items(): m &= res_O[free, i] == v
                c = free[m]; sel += list(c[:max(1, n // len(targets))])
            sel = np.array(sorted(set(sel)))[:n] if sel else free[:n]
            if len(sel) < n: sel = np.concatenate([sel, np.setdiff1d(free, sel)[:n - len(sel)]])
        else: sel = free[:n]
        res_used[sel] = True; E.add(res_t[sel], res_O[sel], res_Y[sel]); return len(sel)
    def grpo(P, E, n_roll, episodes, w=None, refs=(), replay=None):
        used = 0; w = np.ones(len(episodes)) / len(episodes) if w is None else w / w.sum()
        while used < n_roll:
            G = {k: np.zeros_like(v) for k, v in P.items()}
            for _ in range(16):
                t, o, y = episodes[rng.choice(len(episodes), p=w)]; trajs = []; rs = []
                for k in range(8):
                    obs, st = V.rollout(P, t, o, rng); used += 1; trajs.append(st); rs.append(V.R(E, t, obs, y))
                adv = np.array(rs) - np.mean(rs)
                for a_, st in zip(adv, trajs):
                    for s, a in st: V.add_grad(P, G, t, s, a, a_ / 128)
            for k in P:
                P[k] += 3.0 * G[k]
                for ref, b in refs: P[k] -= b * (P[k] - ref[k])
            if replay: P = V.imitate(P, [replay[j] for j in rng.choice(len(replay), min(64, len(replay)), replace=False)], epochs=1, lr=0.02)
        return P
    def failures(P, E):
        out = []
        for t, o, y in bank:
            obs, _ = V.rollout(P, t, o, rng, greedy=True)
            if (E.p1(t, obs) > 0.5) != y: out.append((t, obs))
        return out
    def correct_traj(P, E):
        rep = []
        for t, o, y in bank:
            obs, st = V.rollout(P, t, o, rng, greedy=True)
            if (E.p1(t, obs) > 0.5) == y: rep += [(t, s, a) for s, a in st]
        return rep
    def fail_w(P, E):
        return np.array([0.8 if (E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) != y else 0.2 for t, o, y in bank])
    out = {}; CYC = 6
    # A
    E = E0.copy(); recon(E, BUD); out["A full reconstruction SFT"] = (Ps, E)
    # B
    E = E0.copy(); recon(E, BUD // 2); out["B reconstruction SFT -> GRPO"] = (grpo(V.copyP(Ps), E, BUD // 2, bank), E)
    # C iterative error-driven SFT
    P, E = V.copyP(Ps), E0.copy()
    for c in range(CYC):
        recon(E, BUD // (2 * CYC), failures(P, E)); pairs = []; n = 0
        fl = [(t, o, y) for (t, o, y), wi in zip(bank, fail_w(P, E)) if wi > 0.5] or bank
        while n < BUD // (2 * CYC):
            t, o, y = fl[rng.integers(len(fl))]; obs, st = V.rollout(P, t, o, rng); n += 1
            if V.R(E, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
        if pairs: P = V.imitate(P, pairs + correct_traj(P, E))
    out["C iterative error-driven SFT"] = (P, E)
    # D iterative error-driven RL (knowledge fixed)
    P, E = V.copyP(Ps), E0.copy()
    for c in range(CYC): P = grpo(P, E, BUD // CYC, bank, fail_w(P, E))
    out["D iterative error-driven RL"] = (P, E)
    # E alternating untargeted reconstruction / RL
    P, E = V.copyP(Ps), E0.copy()
    for c in range(CYC): recon(E, BUD // (2 * CYC)); P = grpo(P, E, BUD // (2 * CYC), bank)
    out["E alternating reconstruction / RL"] = (P, E)
    # F adaptive
    P, E = V.copyP(Ps), E0.copy()
    for c in range(CYC):
        recon(E, BUD // (2 * CYC), failures(P, E)); P = grpo(P, E, BUD // (2 * CYC), bank, fail_w(P, E), replay=correct_traj(P, E))
    out["F adaptive (targeted recon + failure RL + replay)"] = (P, E)
    # G PKPO: F + dual references + gating on the check set
    P, E = V.copyP(Ps), E0.copy(); Pacc = V.copyP(Ps); best = acc(P, E, check).mean(); rejected = 0
    for c in range(CYC):
        E_try = E.copy(); recon(E_try, BUD // (2 * CYC), failures(P, E))
        P_try = grpo(V.copyP(P), E_try, BUD // (2 * CYC), bank, fail_w(P, E_try), refs=((Ps, 0.0005), (Pacc, 0.002)), replay=correct_traj(P, E_try))
        a = acc(P_try, E_try, check).mean()
        if a >= best - 0.002: P, E, Pacc, best = P_try, E_try, V.copyP(P_try), max(best, a)
        else: rejected += 1
    out["G PKPO (dual refs + gating)"] = (P, E)
    base = acc(Ps, E0, test); res = {"start (trajectory SFT, benchmark knowledge)": (100 * base.mean(), 100.0, 0.0)}
    for k, (P, E) in out.items():
        a = acc(P, E, test); res[k] = (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean())
    res["_G rejected cycles"] = (rejected, 0, 0)
    return res
if __name__ == "__main__":
    import sys
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5; setting = sys.argv[2] if len(sys.argv) > 2 else "C"
    allr = {}
    for s in range(seeds):
        for k, v in run(s, setting).items(): allr.setdefault(k, []).append(v)
    print(f"mock 11, setting {setting}, {seeds} seeds, budget {BUD} units; preserved / recovered vs the start model")
    print(f"  {'method':50s} {'accuracy':>11s} {'preserved':>10s} {'recovered':>10s}")
    for k, v in allr.items():
        v = np.array(v); m = v.mean(0); sd = v.std(0)
        print(f"  {k:50s} {m[0]:6.1f}±{sd[0]:3.1f} {m[1]:10.1f} {m[2]:10.1f}")
