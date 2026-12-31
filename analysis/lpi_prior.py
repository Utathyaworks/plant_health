"""Latent Profile Inference, CPU parts (fit on TRAINING plants only).
1. Hierarchical empirical-Bayes prior per attribute: species <- genus <- family <- global.
     p(v | family) = (n_fam,v + a_f * p0(v)) / (n_fam + a_f);  p(v | genus) = (n_gen,v + a_g * p(v | family)) / (n_gen + a_g)
   single-valued attributes (vipaka, virya): categorical; multi-valued (rasa): one Bernoulli per value, same shrinkage.
   a_f, a_g chosen by leave-one-plant-out log-likelihood on training plants (the plant's own facts removed from its counts).
2. Learned compatibility between attributes: log p(rasa_r | vipaka/virya value) - log p(rasa_r), per rasa value, from training plants,
   additive smoothing (replaces hand-written doctrine rules; the hand rules are reported for comparison).
3. Ceiling on test plants with the TRUE genus/family: accuracy and log-likelihood of the prior; prior combined with the
   compatibility of the relatives' expected rasa.
Writes lpi_tables.json: per attribute, global / family / genus distributions and the shrinkage strengths, and the compatibility
tables, for the test-time combination with the model's own probes and recognition."""
import json, math, collections as C
D = "./kb/tables/"; O = "./paperfig/"
S = json.load(open("./split/split_v2.json")); T = set(S["test_plants"])
PL = {p["id"]: p for p in map(json.loads, open(D + "plants.jsonl"))}
A = C.defaultdict(lambda: C.defaultdict(set))
for r in map(json.loads, open(D + "plant_property.jsonl")):
    if r["part_scope"] == "plant_level" or r["part"] is None: A[r["property"]][r["plant"]].add(r["value"])
TR = [p for p in PL if p not in T]
V = {"vipaka": ["katu", "madhura", "amla"], "virya": ["ushna", "sheeta"], "rasa": ["madhura", "amla", "lavana", "katu", "tikta", "kashaya"]}
MULTI = {"rasa"}
def counts(att, plants, key):
    c = C.defaultdict(C.Counter); n = C.Counter()
    for p in plants:
        vs = A[att].get(p)
        if not vs or (att not in MULTI and len(vs) != 1): continue
        k = PL[p].get(key) or "?"; n[k] += 1
        for v in vs: c[k][v] += 1
    return c, n
def dist(c, n, base, a, vals, multi):
    if multi: return {v: (c[v] + a * base[v]) / (n + a) for v in vals}
    return {v: (c[v] + a * base[v]) / (n + a) for v in vals}
def fit(att):
    vals = V[att]; multi = att in MULTI
    P = [p for p in TR if A[att].get(p) and (multi or len(A[att][p]) == 1)]
    g0 = C.Counter(v for p in P for v in A[att][p]); N = len(P)
    p0 = {v: (g0[v] + 1) / (N + len(vals)) for v in vals} if not multi else {v: (g0[v] + 1) / (N + 2) for v in vals}
    cf, nf = counts(att, P, "family"); cg, ng = counts(att, P, "genus")
    def ll(af, ag, plants, loo):
        s = 0.0
        for p in plants:
            f, g = PL[p].get("family") or "?", PL[p].get("genus") or "?"; own = A[att][p] if loo else set()
            fc = C.Counter(cf[f]); gc = C.Counter(cg[g]); fn, gn = nf[f] - (1 if loo else 0), ng[g] - (1 if loo else 0)
            for v in own: fc[v] -= 1; gc[v] -= 1
            pf = dist(fc, fn, p0, af, vals, multi); pg = dist(gc, gn, pf, ag, vals, multi)
            if multi:
                s += sum(math.log(max(1e-9, pg[v] if v in A[att][p] else 1 - pg[v])) for v in vals)
            else:
                s += math.log(max(1e-9, pg[next(iter(A[att][p]))]))
        return s
    grid = [0.25, 0.5, 1, 2, 4, 8, 16]
    af, ag = max(((x, y) for x in grid for y in grid), key=lambda t: ll(*t, P, True))
    return dict(vals=vals, multi=multi, p0=p0, a_f=af, a_g=ag, fam={k: dict(v) for k, v in cf.items()}, nfam=dict(nf),
                gen={k: dict(v) for k, v in cg.items()}, ngen=dict(ng)), ll
def prior(tab, fam, gen):
    vals, multi = tab["vals"], tab["multi"]
    pf = dist(C.Counter(tab["fam"].get(fam, {})), tab["nfam"].get(fam, 0), tab["p0"], tab["a_f"], vals, multi)
    return dist(C.Counter(tab["gen"].get(gen, {})), tab["ngen"].get(gen, 0), pf, tab["a_g"], vals, multi)
TAB = {}
for att in ("vipaka", "virya", "rasa"):
    TAB[att], _ = fit(att)
    t = TAB[att]; P = [p for p in T if A[att].get(p) and (t["multi"] or len(A[att][p]) == 1)]
    has_g = [p for p in P if t["ngen"].get(PL[p].get("genus"), 0) > 0]
    def acc(ps, flat=False):
        h = ll_ = 0.0
        for p in ps:
            pr = t["p0"] if flat else prior(t, PL[p].get("family") or "?", PL[p].get("genus") or "?")
            if t["multi"]:
                top = max(pr, key=pr.get); h += top in A[att][p]
                ll_ += sum(math.log(max(1e-9, pr[v] if v in A[att][p] else 1 - pr[v])) for v in t["vals"]) / len(t["vals"])
            else:
                y = next(iter(A[att][p])); h += max(pr, key=pr.get) == y; ll_ += math.log(max(1e-9, pr[y]))
        return 100 * h / max(1, len(ps)), ll_ / max(1, len(ps))
    print(f"{att:6s} a_f={t['a_f']} a_g={t['a_g']} | test plants {len(P)}: hierarchical {acc(P)[0]:.1f}% (LL {acc(P)[1]:.3f}) vs global {acc(P, True)[0]:.1f}% (LL {acc(P, True)[1]:.3f})"
          f" | with genus relative ({len(has_g)}): {acc(has_g)[0]:.1f}% vs global {acc(has_g, True)[0]:.1f}%" + ("  [rasa: top value in the plant's set]" if t["multi"] else ""))
# learned compatibility: log p(rasa r | value) - log p(rasa r), from training plants
COMP = {}
for att in ("vipaka", "virya"):
    P = [p for p in TR if len(A[att].get(p, ())) == 1 and A["rasa"].get(p)]
    by = C.defaultdict(list); [by[next(iter(A[att][p]))].append(p) for p in P]
    base = {r: (sum(r in A["rasa"][p] for p in P) + 1) / (len(P) + 2) for r in V["rasa"]}
    COMP[att] = {v: {r: math.log((sum(r in A["rasa"][p] for p in ps) + 1) / (len(ps) + 2)) - math.log(base[r]) for r in V["rasa"]} for v, ps in by.items()}
    COMP[att + "_base"] = base
    # check on test plants with the TRUE rasa (ceiling for the compatibility table alone) and with the relatives' expected rasa
    Q = [p for p in T if len(A[att].get(p, ())) == 1 and A["rasa"].get(p)]
    def comp_pred(p, rasa_probs):
        pr = prior(TAB[att], PL[p].get("family") or "?", PL[p].get("genus") or "?")
        sc = {v: math.log(pr[v]) + sum(rp * COMP[att].get(v, {}).get(r, 0) for r, rp in rasa_probs.items()) for v in TAB[att]["vals"]}
        return max(sc, key=sc.get)
    tru = sum(comp_pred(p, {r: 1.0 for r in A["rasa"][p]}) == next(iter(A[att][p])) for p in Q) / len(Q)
    rel = sum(comp_pred(p, prior(TAB["rasa"], PL[p].get("family") or "?", PL[p].get("genus") or "?")) == next(iter(A[att][p])) for p in Q) / len(Q)
    print(f"{att:6s} prior + learned compatibility: with the plant's true rasa {100*tru:.1f}% | with relatives' expected rasa {100*rel:.1f}%  (n={len(Q)})")
json.dump({"tables": TAB, "compat": COMP}, open(O + "lpi_tables.json", "w"))
print("wrote lpi_tables.json")
