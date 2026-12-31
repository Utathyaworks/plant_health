"""Mock 19 (numpy, synthetic): adaptive restorative residuals on Method E (mock 11 world C, 6 x (4,000 KR + 4,000 RL units)).
Diagnostic (plain Method E, dev 512, not charged): AUROC of entropy, entropy change, JS(pi0||pit), suppression of the original
action, capability regression for (a) next-interval forgetting of currently-correct episodes, (b) present regression vs pi0;
and knowledge- vs policy-induced regression per cycle.
Restoration (identical op for every arm): on monitored training episodes where pi0's greedy trajectory is still right under the
current table and the current policy's is wrong (C>0), target q(s) = softmax(z_t + a(s)(z0 - z_t)), a(s) = min(1, 2 rho(s)), on
pi0's trajectory states; plus protection (lambda 1): current policy's own distribution on its states of recovered episodes
(pi0 wrong, pi_t right). 5 distillation steps. Monitoring: every 8 GRPO updates, 128 rotating training episodes
(1 unit each, greedy pi_t rollout; pi0's trajectory is fixed, so its value is a table lookup); distillation 1 unit per trajectory
per step. Trigger: EMA (0.8) of mean pressure above threshold on 2 consecutive checks; threshold set so that it would fire 5 times
over the seed's own Method E run (training episodes only), giving every trigger a matched restoration budget.
  A Method E   B fixed schedule (every 4th check; rho_B for a)   C random trigger (same count as F; rho_B)
  D rho = (1-H) D C   E rho = H D C   F rho = S C (Plan B)   G rho = C   H rho = S   I Plan B trigger + replay of pi0 trajectories
  J Plan B trigger + parameter interpolation toward pi0 by mean a, no distillation"""
import numpy as np, mock10 as V, mock11 as M
T, J, CYC, KR, RLU, NM, EVERY = V.T, V.J, 6, 4000, 4000, 128, 8
def pr(P, t, s): return V.softmax(V.logits(P, t, s))
def js(p, q):
    m = (p + q) / 2; f = lambda a, b: np.sum(np.where(a > 0, a * np.log((a + 1e-12) / (b + 1e-12)), 0))
    return 0.5 * f(p, m) + 0.5 * f(q, m)
def auroc(score, lab):
    score, lab = np.asarray(score, float), np.asarray(lab, bool)
    if lab.sum() == 0 or (~lab).sum() == 0: return np.nan
    r = np.argsort(np.argsort(score + 1e-9 * np.random.default_rng(0).random(len(score)))) + 1
    return (r[lab].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (~lab).sum())

def run(seed):
    rng = np.random.default_rng(seed); gen = V.make_world("C", rng)
    E0 = M.LearnEval(*M.draw(gen, rng, 3000)); res_t, res_O, res_Y = M.draw(gen, rng, 100000)
    test = [(t, *gen(t)) for t in rng.integers(0, T, 4000)]; bank = [(t, *gen(t)) for t in rng.integers(0, T, 2000)]
    dev = [(t, *gen(t)) for t in rng.integers(0, T, 512)]
    P0 = V.new_policy(); pairs = []
    for _ in range(6000):
        t = rng.integers(T); o, y = gen(t); obs, st = V.rollout(P0, t, o, rng)
        if V.R(E0, t, obs, y) > 0.5: pairs += [(t, s, a) for s, a in st]
    Ps = V.imitate(V.new_policy(), pairs)
    traj0 = [V.rollout(Ps, t, o, rng, greedy=True) for t, o, y in bank]; dtraj0 = [V.rollout(Ps, t, o, rng, greedy=True) for t, o, y in dev]

    def signals(P, t, st0):
        H, D, S = [], [], []
        for s, a in st0:
            p0, pt = pr(Ps, t, s), pr(P, t, s); k = (pt > 0).sum()
            H.append(-np.sum(np.where(pt > 0, pt * np.log(pt + 1e-12), 0)) / np.log(max(k, 2))); D.append(js(p0, pt))
            S.append(1 - np.exp(-max(0.0, np.log((p0[a] + 1e-6) / (pt[a] + 1e-6)))))
        return np.array(H), np.array(D), np.array(S)
    def rho_states(kind, H, D, S, C):
        return {"low": (1 - H) * D * C, "high": H * D * C, "B": S * C, "C": np.full(len(H), C), "S": S}[kind]
    def monitor(P, E, idx):
        out = []
        for i in idx:
            t, o, y = bank[i]; ob0, st0 = traj0[i]; r0 = V.R(E, t, ob0, y); obt, stt = V.rollout(P, t, o, rng, greedy=True)
            rt = V.R(E, t, obt, y); H, D, S = signals(P, t, st0); out.append((i, max(0.0, r0 - rt) if r0 > 0.5 else 0.0, H, D, S, r0, rt, stt))
        return out
    def restore(P, mon, kind, mode="distil"):
        tgt, prot = [], []
        for i, C, H, D, S, r0, rt, stt in mon:
            t = bank[i][0]
            if C > 0.5:
                al = np.minimum(1.0, 2.0 * rho_states(kind, H, D, S, C))
                for (s, a), a_ in zip(traj0[i][1], al): tgt.append((t, s, a, a_))
            elif r0 < 0.5 and rt > 0.5:
                for s, a in stt: prot.append((t, s, pr(P, t, s)))
        units = 0
        if not tgt: return P, 0
        if mode == "interp":
            a = np.mean([x[3] for x in tgt]); return {k: P[k] + a * (Ps[k] - P[k]) for k in P}, 0
        if mode == "replay":
            P = V.imitate(P, [(t, s, a) for t, s, a, _ in tgt], epochs=5, lr=0.3); return P, 5 * len(tgt) // 3
        Q = []
        for t, s, a, al in tgt:
            z0, zt = V.logits(Ps, t, s), V.logits(P, t, s); Q.append((t, s, V.softmax(np.where(np.isfinite(zt), zt + al * (z0 - zt), -np.inf))))
        data = Q + prot
        for _ in range(5):
            G = {k: np.zeros_like(v) for k, v in P.items()}
            for t, s, q in data:
                d = np.nan_to_num(q - pr(P, t, s)); G["th"][t] += d
                for i, v in s.items(): G["ph"][t, i, v] += d
            for k in P: P[k] += 10.0 * G[k] / len(data)
            units += len(data) // 3
        return P, units

    def method(trig=None, kind="B", mode="distil", thr=None, sched=None, log=False):
        P, E = V.copyP(Ps), E0.copy(); ptr = 0; upd = 0; m = {k: 0.0 for k in ("low", "high", "B", "C", "S")}; above = 0
        events = 0; rot = 0; series = {k: [] for k in m}; diag = []; decomp = []; prev_dev = None; prevH = None; nchk = 0
        for c in range(CYC):
            if log:
                Pold, Eold = V.copyP(P), E.copy()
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
                upd += 1
                if upd % EVERY: continue
                nchk += 1
                if log:  # diagnostic on dev (not charged)
                    cur = []
                    for (t, o, y), (ob0, st0) in zip(dev, dtraj0):
                        obt, _ = V.rollout(P, t, o, rng, greedy=True); rt = V.R(E, t, obt, y); r0 = V.R(E, t, ob0, y)
                        H, D, S = signals(P, t, st0); cur.append((rt > 0.5, r0 > 0.5, H.mean(), D.mean(), S.mean(), max(0, r0 - rt)))
                    if prev_dev is not None:
                        for (ok_now, *_), (ok_prev, r0ok, H, D, S, C), hp in zip(cur, prev_dev, prevH):
                            if ok_prev: diag.append(("next", not ok_now, H, H - hp, D, S, C))
                    for ok, r0ok, H, D, S, C in cur:
                        if r0ok: diag.append(("now", not ok, H, 0, D, S, C))
                    prevH = [x[2] for x in prev_dev] if prev_dev is not None else [x[2] for x in cur]; prev_dev = cur
                if trig is None and not log: continue
                idx = (np.arange(NM) + rot) % len(bank); rot += NM; mon = monitor(P, E, idx)
                if trig is not None: left -= NM
                for k in m:
                    v = np.mean([rho_states(k, H, D, S, C).mean() for _, C, H, D, S, *_ in mon]); m[k] = 0.8 * m[k] + 0.2 * v; series[k].append(m[k])
                if trig is None: continue
                if trig == "sched": fire = nchk % 4 == 0
                elif trig == "rand": fire = nchk in sched
                else:
                    above = above + 1 if m[trig] > thr else 0; fire = above >= 2
                if fire:
                    above = 0; P, u = restore(P, mon, kind, mode); left -= u; events += 1
            if log:  # knowledge- vs policy-induced regression on dev
                a00 = np.array([(Eold.p1(t, V.rollout(Pold, t, o, rng, greedy=True)[0]) > .5) == y for t, o, y in dev])
                a10 = np.array([(E.p1(t, V.rollout(Pold, t, o, rng, greedy=True)[0]) > .5) == y for t, o, y in dev])
                a11 = np.array([(E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > .5) == y for t, o, y in dev])
                decomp.append((100 * (a00 & ~a10).mean(), 100 * (a10 & ~a11).mean(), 100 * (~a00 & a10).mean(), 100 * (~a10 & a11).mean()))
        return P, E, events, series, diag, decomp, nchk
    def acc(P, E): return np.array([(E.p1(t, V.rollout(P, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in test])
    base = np.array([(E0.p1(t, V.rollout(Ps, t, o, rng, greedy=True)[0]) > 0.5) == y for t, o, y in test])
    res = {"start (trajectory SFT)": (base, 0)}
    P, E, _, series, diag, decomp, nchk = method(log=True); res["A Method E"] = (acc(P, E), 0)
    def calib(v, target=5):
        best = (99, np.inf)
        for th in sorted(set(v)):
            ab = n = 0
            for x in v:
                ab = ab + 1 if x > th else 0
                if ab >= 2: n += 1; ab = 0
            if abs(n - target) < best[0]: best = (abs(n - target), th)
        return best[1]
    thr = {k: calib(v) for k, v in series.items()}
    P, E, ev, *_ = method("B", "B", thr=thr["B"]); res["F Plan B: suppression x regression"] = (acc(P, E), ev); evF = ev
    P, E, ev, *_ = method("sched", "B"); res["B fixed schedule"] = (acc(P, E), ev)
    P, E, ev, *_ = method("rand", "B", sched=set(rng.choice(np.arange(1, nchk + 1), max(evF, 1), replace=False))); res["C random trigger"] = (acc(P, E), ev)
    P, E, ev, *_ = method("low", "low", thr=thr["low"]); res["D Plan A-low: (1-H) x JS x regression"] = (acc(P, E), ev)
    P, E, ev, *_ = method("high", "high", thr=thr["high"]); res["E Plan A-high: H x JS x regression"] = (acc(P, E), ev)
    P, E, ev, *_ = method("C", "C", thr=thr["C"]); res["G regression alone"] = (acc(P, E), ev)
    P, E, ev, *_ = method("S", "S", thr=thr["S"]); res["H suppression alone"] = (acc(P, E), ev)
    P, E, ev, *_ = method("B", "B", mode="replay", thr=thr["B"]); res["I Plan B trigger + replay"] = (acc(P, E), ev)
    P, E, ev, *_ = method("B", "B", mode="interp", thr=thr["B"]); res["J Plan B trigger + interpolation, no distil"] = (acc(P, E), ev)
    out = {k: (100 * a.mean(), 100 * a[base].mean(), 100 * a[~base].mean(), ev) for k, (a, ev) in res.items()}
    au = {}
    for w in ("next", "now"):
        d = [x for x in diag if x[0] == w]; lab = [x[1] for x in d]
        au[w] = [auroc([x[j] for x in d], lab) for j in (2, 3, 4, 5, 6)] + [auroc([-x[2] for x in d], lab), np.mean(lab)]
    return out, au, np.array(decomp).sum(0)

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    seeds = int(sys.argv[1])
    with Pool(min(seeds, 8)) as pl: R = pl.map(run, range(seeds))
    keys = list(R[0][0]); A = np.array([[r[0][k] for k in keys] for r in R]); ia = keys.index("A Method E")
    print(f"mock 19 restorative residuals, world C, {seeds} paired seeds, 48,000 units (monitoring + distillation counted)")
    print(f"  {'method':44s} {'accuracy':>10s} {'pres':>6s} {'recov':>6s} {'events':>6s} {'d vs A, 95% CI (wins)':>26s}")
    for i, k in enumerate(keys):
        m = A[:, i].mean(0); d = A[:, i, 0] - A[:, ia, 0]; h = 2.262 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
        print(f"  {k:44s} {m[0]:5.1f}±{A[:, i, 0].std():3.1f} {m[1]:6.1f} {m[2]:6.1f} {m[3]:6.1f}   {d.mean():+5.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}] ({(d>0).sum()}/{len(d)})")
    names = ["entropy H", "entropy change", "JS drift", "suppression S", "regression C", "low entropy (1-H)"]
    for w, lab in (("next", "next-interval forgetting (currently correct dev episodes)"), ("now", "present regression vs pi0 (pi0-correct dev episodes)")):
        a = np.nanmean([r[1][w] for r in R], 0); print(f"  AUROC, {lab}; base rate {100*a[6]:.1f}%:")
        print("    " + ", ".join(f"{n} {v:.2f}" for n, v in zip(names, a[:6])))
    dc = np.mean([r[2] for r in R], 0)
    print(f"  per-run sums over 6 cycles (dev, % of episodes): knowledge-induced regression {dc[0]:.1f}, policy-induced regression {dc[1]:.1f}; knowledge-induced recovery {dc[2]:.1f}, policy-induced recovery {dc[3]:.1f}")
