"""Mock 13 (numpy, synthetic): Knowledge-Policy Synchronisation (KPS). World, start model, reward, budget = mock 11.
Units: 1 per reconstruction (KR) example, 1 per rollout; diagnostics on the dev set (gap estimates) are counted;
preservation gradients (64 replay pairs) are counted as 16 units per update. Test is used only for the final score.
  Experiment A: fixed-frequency alternation, 1/6/12/24/48 cycles (KR 24k + GRPO 24k, rollout remainder carried over).
  Experiment B: interaction I = A(K1,pi1)-A(K1,pi0)-A(K0,pi1)+A(K0,pi0) per cycle on dev (offline, not counted).
  Experiment C arms: D fixed loop with rejection-sampling SFT; E adaptive + RS-SFT; F adaptive + GRPO;
  G F + projection of the RL gradient against the preservation gradient (replay of start-model correct trajectories);
  I F + the same per-update norm reduction as G, no projection; H random switching with F's RL share."""
import numpy as np, mock10 as V, mock11 as M
T, J, BUD, BLK, GAP_EP = V.T, V.J, 48000, 1000, 16

def run(seed, tau=None, trace=False):
    rng = np.random.default_rng(seed); gen = V.make_world("C", rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); res_t, res_O, res_Y = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; dev = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    def acc(P, E, eps): return np.array([(E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in eps])
    pres = []  # start model's correct greedy trajectories on the bank (preservation replay)
    for t, o, y in bank:
        obs, st = V.rollout(Ps, t, o, rng, greedy=True)
        if (E0.p1(t, obs) > 0.5) == y: pres += [(t, s, a) for s, a in st]

    class Run:
        def __init__(s, mode="grpo", proj=0.0, normmatch=False):
            s.P, s.E, s.ptr, s.carry = V.copyP(Ps), E0.copy(), 0, 0
            s.mode, s.proj, s.nm = mode, proj, normmatch; s.used = 0; s.kr = 0; s.rl = 0; s.diag = 0
            s.stats = []  # (cos, retained)
        def recon(s, n):
            sl = slice(s.ptr, s.ptr + n); s.E.add(res_t[sl], res_O[sl], res_Y[sl]); s.ptr += n; s.kr += n; s.used += n
        def policy(s, n, flush=False):
            s.rl += n; s.used += n
            if s.mode == "sft":
                pr = []
                for _ in range(n):
                    t, o, y = bank[rng.integers(len(bank))]; obs, st = V.rollout(s.P, t, o, rng)
                    if V.R(s.E, t, obs, y) > 0.5: pr += [(t, a, b) for a, b in st]
                if pr: s.P = V.imitate(s.P, pr, epochs=1)
                return
            allow = n + s.carry
            while allow >= 128 or (flush and allow > 0):
                G = {k: np.zeros_like(v) for k, v in s.P.items()}; k_ = min(128, allow)
                for _ in range(max(1, k_ // 8)):
                    t, o, y = bank[rng.integers(len(bank))]; tr, rs = [], []
                    for _ in range(8):
                        obs, st = V.rollout(s.P, t, o, rng); tr.append(st); rs.append(V.R(s.E, t, obs, y))
                    adv = np.array(rs) - np.mean(rs)
                    for a_, st in zip(adv, tr):
                        for st_, a in st: V.add_grad(s.P, G, t, st_, a, a_ / 128)
                allow -= k_
                if s.proj > 0 or s.nm:
                    GP = {k: np.zeros_like(v) for k, v in s.P.items()}
                    for j in rng.choice(len(pres), 64, replace=False): V.add_grad(s.P, GP, *pres[j], 1 / 64)
                    s.used += 16; s.diag += 16
                    g = np.concatenate([G[k].ravel() for k in G]); gp = np.concatenate([GP[k].ravel() for k in GP])
                    dot = g @ gp; ng = np.linalg.norm(g) + 1e-12; cos = dot / (ng * (np.linalg.norm(gp) + 1e-12))
                    gt = g - s.proj * min(0.0, dot) / (gp @ gp + 1e-12) * gp
                    ret = np.linalg.norm(gt) / ng; s.stats.append((cos, ret))
                    if s.nm: gt = g * ret  # same norm, original direction
                    off = 0
                    for k in G: m = G[k].size; G[k] = gt[off:off + m].reshape(G[k].shape); off += m
                for k in s.P: s.P[k] += 3.0 * G[k]
            s.carry = allow
        def gap(s):
            vb, vp = [], []
            for j in rng.integers(0, len(dev), GAP_EP):
                t, o, y = dev[j]; rs = [V.R(s.E, t, V.rollout(s.P, t, o, rng)[0], y) for _ in range(8)]
                vb.append(max(rs)); vp.append(np.mean(rs))
            s.used += 8 * GAP_EP; s.diag += 8 * GAP_EP
            return float(np.mean(vb) - np.mean(vp))

    out, info = {}, {}
    # Experiment A (+B interaction)
    devB = dev[:500]
    for cyc in (1, 6, 12, 24, 48):
        r = Run(); n = BUD // (2 * cyc); Isum = []
        for c in range(cyc):
            K0, p0 = r.E.copy(), V.copyP(r.P); r.recon(n); K1 = r.E; r.policy(n, flush=(c == cyc - 1))
            if cyc in (6, 12, 24):
                Isum.append(acc(r.P, K1, devB).mean() - acc(p0, K1, devB).mean() - acc(r.P, K0, devB).mean() + acc(p0, K0, devB).mean())
        out[f"A{(1,6,12,24,48).index(cyc)+1} fixed, {cyc} cycles"] = r
        if Isum: info[f"I_{cyc}"] = 100 * np.array(Isum)
    # D fixed loop with rejection-sampling SFT (6 and 24 cycles)
    for cyc in (6, 24):
        r = Run("sft"); n = BUD // (2 * cyc)
        for c in range(cyc): r.recon(n); r.policy(n)
        out[f"D fixed loop, RS-SFT, {cyc} cycles"] = r
    # adaptive synchronisation
    def adaptive(mode, proj=0.0, nm=False, sched=None):
        r = Run(mode, proj, nm); seq = []; gaps = []
        while BUD - r.used >= BLK:
            if sched is not None: do_rl = sched[len(seq)] if len(seq) < len(sched) else False
            else: g = r.gap(); gaps.append(g); do_rl = g > tau
            if BUD - r.used < BLK: break
            if do_rl: r.policy(BLK)
            else: r.recon(BLK)
            seq.append(do_rl)
        if r.mode == "grpo": r.policy(0, flush=True)
        r.seq, r.gaps = seq, gaps; return r
    out["E adaptive sync, RS-SFT"] = adaptive("sft")
    F = adaptive("grpo"); out["F adaptive sync, GRPO"] = F
    out["G F + gradient projection (alpha=1)"] = adaptive("grpo", proj=1.0)
    out["I F + matched norm reduction"] = adaptive("grpo", nm=True)
    sched = list(rng.permutation(F.seq)) + [False] * 64
    out["H random switching (F's RL share)"] = adaptive("grpo", sched=sched)
    base = acc(Ps, E0, test); res = {"start (trajectory SFT)": (100 * base.mean(), 100.0, 0.0, 0, 0, 0)}
    for k, r in out.items():
        a = acc(r.P, r.E, test)
        res[k] = (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean(), r.kr, r.rl, r.diag)
    for k in ("G F + gradient projection (alpha=1)", "I F + matched norm reduction"):
        st = np.array(out[k].stats); info[k] = (100 * (st[:, 0] < 0).mean(), st[:, 0].mean(), st[:, 1].mean())
    info["F_gaps"] = F.gaps
    return res, info

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    seeds = int(sys.argv[1]); tau = float(sys.argv[2])
    with Pool(min(seeds, 8)) as p: R = p.starmap(run, [(s, tau) for s in range(seeds)])
    keys = list(R[0][0]); A = np.array([[r[0][k] for k in keys] for r in R])
    print(f"mock 13 KPS, world C, {seeds} paired seeds, budget {BUD} units (all counted), tau={tau}")
    print(f"  {'method':40s} {'accuracy':>10s} {'pres':>6s} {'recov':>6s} {'regr':>6s} {'KR':>6s} {'RL':>6s} {'diag':>5s} {'d vs A2 (paired)':>17s}")
    i2 = keys.index("A2 fixed, 6 cycles")
    for i, k in enumerate(keys):
        m, sd = A[:, i].mean(0), A[:, i, 0].std(); d = A[:, i, 0] - A[:, i2, 0]
        print(f"  {k:40s} {m[0]:5.1f}±{sd:3.1f} {m[1]:6.1f} {m[2]:6.1f} {100-m[1]:6.1f} {m[3]:6.0f} {m[4]:6.0f} {m[5]:5.0f}"
              f"  {d.mean():+5.2f}±{d.std()/np.sqrt(len(d)):.2f} ({(d>0).sum()}/{len(d)})")
    for c in (6, 12, 24):
        I = np.array([r[1][f"I_{c}"] for r in R]); print(f"  interaction I, {c} cycles: mean/cycle {I.mean():+.2f} pp, sum {I.sum(1).mean():+.2f} pp")
    for k in ("G F + gradient projection (alpha=1)", "I F + matched norm reduction"):
        s = np.array([r[1][k] for r in R]).mean(0); print(f"  {k}: conflict {s[0]:.0f}% of updates, mean cos {s[1]:+.3f}, norm retained {s[2]:.2f}")
    g = np.concatenate([r[1]["F_gaps"] for r in R]); print(f"  F gap: mean {g.mean():.3f}, quartiles {np.percentile(g,[25,50,75]).round(3)}")
