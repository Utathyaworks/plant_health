"""Mock 12 (numpy, synthetic): KAPO spec. Same world as mock 11 (setting C, learnable knowledge + recall policy).
Arms (identical except the policy update):
  E  rejection-sampling SFT update      H  GRPO update      H-resample  GRPO, resampling instead of reconstruction
Per cycle (10 cycles): mine failures on the training bank (greedy); probe each failure (up to 40 per cycle) with 8 rollouts,
up to 32 if all wrong; all-wrong failures get targeted reconstruction (reservoir examples matching type + observed values;
H-resample: none) and are re-probed with 8 rollouts -> groups: initially solvable (mixed before) / newly activated
(all wrong before, mixed after) / persistently unsolved. Update on mixed groups (E: imitate successes; H: group-relative
gradient), + replay of correct trajectories + pull toward the start policy (same in all arms). Gate: reject the cycle if
more than 1% of the development set's originally correct answers become wrong. Development set = separate training
episodes; test episodes never enter the loop.
Reported: test accuracy / preserved / recovered vs start; activation rate (KR vs resampling); per group, the fraction of
those training failures solved (greedy) at the end."""
import numpy as np, mock10 as V, mock11 as M
T, J = V.T, V.J
def run(seed, cycles=10, per_cycle=40, setting="C", gate="strict"):
    rng = np.random.default_rng(seed); gen = V.make_world(setting, rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); rt, rO, rY = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; dev = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    def correct(P, E, eps): return np.array([(E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in eps])
    dev0 = correct(Ps, E0, dev)
    def arm(update, use_kr):
        P, E = V.copyP(Ps), E0.copy(); used = np.zeros(len(rt), bool); groups = {}; units = 0; act = [0, 0]; rejected = 0
        for c in range(cycles):
            ok = correct(P, E, bank); fail = np.where(~ok)[0]
            if len(fail) == 0: break
            pick = rng.choice(fail, min(per_cycle, len(fail)), replace=False)
            E_try = E.copy(); mixed = []
            for i in pick:
                t, o, y = bank[i]
                def probe(n):
                    nonlocal units
                    res = [V.rollout(P, t, o, rng) for _ in range(n)]; units += n
                    return [(st, V.R(E_try, t, obs, y)) for obs, st in res]
                g = probe(8)
                if any(r > 0.5 for _, r in g):
                    groups.setdefault(i, "initially solvable"); mixed.append((t, g)); continue
                # all wrong after 32: reconstruction (or plain resampling) then re-probe
                if use_kr:
                    obs, _ = V.rollout(P, t, o, rng, greedy=True); m = (rt == t) & ~used
                    for k_, v in obs.items(): m &= rO[:, k_] == v
                    sel = np.where(m)[0][:60]; used[sel] = True; E_try.add(rt[sel], rO[sel], rY[sel]); units += len(sel)
                g2 = probe(8); act[1] += 1
                if any(r > 0.5 for _, r in g2):
                    act[0] += 1; groups.setdefault(i, "newly activated"); mixed.append((t, g2))
                else: groups.setdefault(i, "persistently unsolved")
            P_try = V.copyP(P)
            if update == "sft":
                prs = [(t, s, a) for t, g in mixed for st, r in g if r > 0.5 for s, a in st]
                if prs: P_try = V.imitate(P_try, prs, epochs=2)
            else:
                G = {k: np.zeros_like(v) for k, v in P_try.items()}
                for t, g in mixed:
                    rs = np.array([r for _, r in g]); adv = rs - rs.mean()
                    for a_, (st, _) in zip(adv, g):
                        for s, a in st: V.add_grad(P_try, G, t, s, a, a_ / (len(g) * max(len(mixed), 1)))
                for k in P_try: P_try[k] += 40.0 * G[k]
            rep = [(t, s, a) for (t, o, y), k_ in zip(bank, ok) if k_ for s, a in V.rollout(P, t, o, rng, greedy=True)[1]]
            if rep: P_try = V.imitate(P_try, [rep[j] for j in rng.choice(len(rep), min(200, len(rep)), replace=False)], epochs=1, lr=0.05)
            for k in P_try: P_try[k] -= 0.02 * (P_try[k] - Ps[k])
            d = correct(P_try, E_try, dev)
            cur = correct(P, E, dev)
            okg = (np.mean(~d[dev0]) <= 0.01 + np.mean(~cur[dev0])) if gate == "strict" else (d.mean() >= cur.mean() - 0.005)
            if okg: P, E = P_try, E_try
            else: rejected += 1
        okb = correct(P, E, bank)
        per = {g: [okb[i] for i, gg in groups.items() if gg == g] for g in ("initially solvable", "newly activated", "persistently unsolved")}
        return P, E, act, per, rejected, units
    base = correct(Ps, E0, test); out = {"start": (100 * base.mean(), 100.0, 0.0, None, None, None)}
    for name, upd, kr in (("E rejection-sampling SFT + KR", "sft", True), ("H GRPO + KR (KAPO)", "rl", True), ("H-resample GRPO, no KR", "rl", False)):
        P, E, act, per, rej, units = arm(upd, kr); a = correct(P, E, test)
        out[name] = (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean(), act, per, rej)
    return out
if __name__ == "__main__":
    import sys
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10; gate = sys.argv[2] if len(sys.argv) > 2 else "strict"
    R = {}
    for s in range(seeds):
        for k, v in run(s, gate=gate).items(): R.setdefault(k, []).append(v)
    print(f"mock 12 (KAPO spec), setting C, {seeds} seeds, gate = {gate}")
    print(f"  {'arm':32s} {'test acc':>10s} {'preserved':>10s} {'recovered':>10s} {'activation':>11s} {'rejected':>9s}")
    for k, v in R.items():
        a = np.array([x[:3] for x in v]); m = a.mean(0); sd = a.std(0)
        if v[0][3] is None: print(f"  {k:32s} {m[0]:6.1f}±{sd[0]:3.1f} {m[1]:10.1f} {m[2]:10.1f}"); continue
        act = sum(x[3][0] for x in v) / max(1, sum(x[3][1] for x in v)); rej = np.mean([x[5] for x in v])
        print(f"  {k:32s} {m[0]:6.1f}±{sd[0]:3.1f} {m[1]:10.1f} {m[2]:10.1f} {100*act:10.1f}% {rej:9.1f}")
    print("\n  solved at the end, by group (training failures)")
    for k, v in R.items():
        if v[0][4] is None: continue
        cells = []
        for g in ("initially solvable", "newly activated", "persistently unsolved"):
            xs = [z for x in v for z in x[4][g]]; cells.append(f"{g}: {100*np.mean(xs) if xs else float('nan'):5.1f}% (n={len(xs)})")
        print(f"  {k:32s} " + " | ".join(cells))
